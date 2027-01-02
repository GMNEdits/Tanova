# Changelog

All notable changes to Tanova are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.8.8] - 2027-01-02

**Compositor UX Parity, Dope Sheet, Batched GPU Rendering, 2D Patch Tracker, and Basic RotoPaint**

### Milestone 58 - Basic `RotoPaint` & `v0.8.8` Release Preparation

Pure-Rust dab-based `RotoPaint`, the 46th built-in cartridge, interactive Viewer and Properties authoring, schema-2 `roto_paint` project feature protection, review hardening, and `v0.8.8` release profile optimization.

### Added

- **Pure-Rust Dab-Based Paint Engine (`tanova-render/src/paint.rs`):** Added `PaintDocument`, `PaintStroke`, `PaintTool` (`Brush`, `Clone`, `Reveal`, `Eraser`), `PaintLifetimeMode` / `StrokeLifetime` (`SingleFrame`, `AllFrames`, `FrameRange`), a deterministic zero-whitespace TCL-safe `p1|` codec, radial smoothstep hardness falloff, stroke-local max-alpha capping (no blotchy dab overlap), pre-stroke working-canvas cloning (no self-smearing), fallible `try_sample_rgba` and bilinear reads, tile-preserving untouched tile copy, AOV zero-copy passthrough, and `f64` overflow-safe final `mix`.
- **`RotoPaint` Node Cartridge (`tanova-nodes/src/roto_paint.rs`, 46th built-in node):** Added 2 optional inputs (`bg` primary plate plus `bg2` optional reveal plate) and 14 knobs (`paint_data`, `tool`, `brush_color`, `brush_size`, `brush_hardness`, `brush_opacity`, `brush_spacing`, `clone_offset`, `lifetime`, `lifetime_start`, `lifetime_end`, `mix`, `format_width`, `format_height`), zero-copy passthrough on inactive frames or `mix == 0.0`, standalone project-format inheritance (`stamp_format_extent` plus deferred `inherits_unset_extent`), clone-safe `spatial_input_contexts`, required project feature token `roto_paint` (schema >= 2 so older schema-1 readers reject instead of silently dropping paint), and 0/1/2-input `.tnv`/`.nk` round-trip support.
- **Interactive Viewer Brush/Clone Overlay (`tanova-ui/src/overlay.rs`):** Added live screen-scaled brush radius and inner dashed hardness ring, real-time freehand stroke preview without panning the Viewer, `Ctrl+Click` Clone source reticle (`SRC` plus dashed tether) and offset picker, clone-root commit resolution, and isolated non-coalescing undo boundaries per completed stroke.
- **Dedicated Properties `RotoPaint` Inspector (`tanova-ui/src/properties.rs`):** Added a top-mounted narrow-safe (`280 px`) Paint card with `Brush`/`Clone`/`Reveal`/`Eraser` tool pills, animation-aware single-undo `Clone Offset` plus `[Reset]` and `Lifetime` (`Single Frame` / `All Frames` / `Frame Range`) controls, a scrollable stroke manager with visibility toggle, dimmed inactive-frame rows, individual `[X]` delete, `[Undo Last]`, and `[Clear All]`, hiding raw `paint_data` and eliminating duplicated generic knobs.
- **Release Build Optimization (`Cargo.toml`):** Enabled `[profile.release]` `lto = "thin"` and `codegen-units = 1` for faster shipped Linux/Windows release binaries with zero `unsafe` code, and bumped workspace crates to `v0.8.8`.

### Fixed

- **Paint Memory Governance (`tanova-render/src/paint.rs`):** Enforced `MemoryGovernor` hard caps before allocating retained paint working tiles and per-stroke mask tiles, retaining permits for buffer lifetimes and preventing ungoverned OOM on large or overlapping strokes.
- **Final Mix HDR Overflow (`tanova-render/src/paint.rs`):** Used `f64` overflow-safe final `mix` interpolation for opposite-sign finite HDR extremes (`f32::MAX` vs `-f32::MAX`).
- **Paint Undo Isolation (`tanova-ui/src/overlay.rs`, `tanova-ui/src/properties.rs`):** Wrapped Viewer paint strokes and Properties stroke-manager actions in isolated nested-batch undo boundaries so rapid actions within `400 ms` never coalesce into one Undo step.
- **Animation-Aware Paint and Tracker Controls (`tanova-ui/src/properties.rs`, `tanova-ui/src/overlay.rs`):** Made `RotoPaint` `clone_offset`, `lifetime_start`, `lifetime_end`, and `Ctrl+Click` clone source picks update existing curves at the current frame in one undo step, while preserving animation-aware editing for animated `Tracker` pattern/search sizes.
- **Tracker Resize, Key-Dot & Stale Tracking Fixes (`tanova-ui/src/overlay.rs`, `tanova-app/src/main.rs`):** Fixed `Tracker` Pattern/Search corner 2 and 3 horizontal resize sign inversion, Tracker Y-only key-dot X fallback when the X curve is empty, and invalidated `active_track` across script replacement/open/recovery so stale `TrackCancelled` events never jump the new script's playhead.
- **Changelog Registry Path (`CHANGELOG.md`):** Fixed the Milestone 57 registry test path to `tanova-nodes/tests/core_cartridges.rs`.

### Known Issues & Limitations

- Stroke rasterization executes on the CPU (tile-aware, governor-capped) rather than a WGSL compute shader; very large brush sizes across 4K plates or high stroke counts will rasterize slower than GPU-resident nodes.
- Basic freehand paint scope: stylus pressure/tilt curves, smear/blur/dodge/burn brushes, animated stroke transform/tracker linking, onion-skinning, and per-stroke blend modes are not yet implemented.
- Strokes are rendered in sequential list order without drag-to-reorder layers or nested stroke groups.
- Projects containing `RotoPaint` require schema >= 2 (`roto_paint` feature token) and are intentionally rejected by older `v0.8.7` / schema-1 readers.

### Tests

- Gate 4 passed with `1043 passed, 0 failed`: covered the `tanova-render/src/paint.rs` codec, all 4 tools, lifetimes, proxy scaling, mix overflow, governor hard cap, and unreadable GPU tile error propagation; `tanova-nodes/src/roto_paint.rs` plus `tanova-nodes/tests/core_cartridges.rs` (46 built-ins) and `tanova-nodes/tests/hdr_safety.rs`; `tanova-kernel` (`roto_paint` feature plus deferred format inheritance); `tanova-parse` (0/1/2-input `.tnv`/`.nk` round-trip); `tanova-ui` (overlay live drag, clone picker, isolated undo, clone-root persistence, narrow `280 px` properties, animated controls, Tracker 4-corner resize and Y-only key dots); and `tanova-app` (stale `TrackCancelled` script-replacement guard). Live GUI verification passed on `./target/release/tanova-app` (standalone plus wired `bg`, `Brush`, `Eraser` in `[RGB]`/`[RGBA]`, `Clone` `Ctrl+Click` reticle/copy, `Reveal`, lifetimes, and undo).

### Milestone 57 - 2D Patch Tracker (`Tracker` Node)

Pure-Rust ZNCC 2D point tracking, similarity and projective motion solvers, a 45th built-in `Tracker` cartridge, a background tracking worker with single-undo commits, atomic export baking to `Transform` / `CornerPin2D`, and interactive Viewer gizmos plus Properties transport.

### Added

- **Pure-Rust ZNCC Patch Tracker Engine (`tanova-render/src/{tracker.rs,lib.rs}`):** Added bilinear template sampling and zero-mean normalized cross-correlation (`track_patch_between_rasters`) with `f64` integral-image (`PrefixSums`) O(1) patch mean/variance queries, a two-level box-downsampled pyramid for search apertures `>= 16` pixels, 2D parabolic subpixel peak fitting, `luminance`/`red`/`green`/`blue` scalar channels, flat-patch low-confidence handling, HDR pedestal invariance, fallible GPU-resident readback via `try_sample_rgba` (returning `NodeError` on unreadable tiles), and finite-coordinate / clamped aperture validation (`pattern` `4..=64`, `search` `pattern + 4..=128`, confidence `0.0..=1.0`).
- **Similarity & Projective Motion Solvers (`tanova-render/src/tracker.rs`):** Added centered `f64` Procrustes similarity solving (`solve_tracker_similarity`) with independent per-track translate/rotate/scale flags, separate centroids for translation versus rotation/scale subsets, `0.01..=100.0` scale clamping, and `solve_tracker_matrix` across `none`, `stabilize`, `match_move`, `corner_pin_match`, and `corner_pin_stabilize`; corner-pin modes solve a four-point homography via `Mat3x3::from_quad_to_quad` and fall back to similarity for fewer than four points or collinear/singular quads.
- **`Tracker` Node (45th Built-in Cartridge) (`tanova-nodes/src/tracker.rs`, `tanova-nodes/tests/core_cartridges.rs`):** Added the single-input `Tracker` node with four independent tracks (`track{1..4}` position, `_ref` reference, `_enable`, `_t`/`_r`/`_s` component switches, `_pattern` and `_search` apertures, `_confidence`) plus global `transform`, `reference_frame`, `filter`, `track_channel`, `pattern_mode` (`keyframe`/`every_frame`), and `min_confidence` knobs; zero-copy `Arc` passthrough for `none` and identity/near-identity transforms, proxy-scaled track coordinates, and `perspective_warp_raster_with_gpu` with all 5 `SampleFilter` modes and AOV preservation.
- **Background Tracking Worker & Atomic Commits (`tanova-kernel/src/bus.rs`, `tanova-app/src/main.rs`):** Added `PatchTrackerFn` / `with_patch_tracker`, `KernelMessage::StartTrack` / `CancelTrack`, `TrackDirection` (`Forward`, `Backward`, `StepForward`, `StepBackward`), and `TrackStarted` / `TrackProgress` / `TrackCompleted` / `TrackCancelled` / `TrackFailed` events; `ActiveTrackJob` pulls the upstream input with `ViewportRoi` / `ClipOutputToFormat` / `RenderForExport` stripped, applies `ProxyScale`, cancels cooperatively between frames, and commits keyframe curves plus confidence knobs in one nested `Batch` for an isolated undo boundary; layout-only edits such as `MoveNode` do not abort an active track, cancel commits the tracked prefix and invalidates `PlaybackRamCache`, and completion advances the playhead to the landed frame.
- **Tracker Export Bake (`tanova-nodes/src/tracker.rs`, `tanova-app/src/main.rs`):** Added `build_tracker_export_batch` and `TrackerExportKind` to bake enabled track curves into a new `Transform` (`match_move` / `stabilize`) or `CornerPin2D` (`corner_pin_match` / `corner_pin_stabilize`) node in one atomic undoable batch, collecting frames from both `trackN` and `trackN_ref` curves, resolving clone-root curves and enable flags for cloned Trackers, unwrapping multi-turn rotation, and preserving the selected filter.
- **Interactive Viewer Gizmos, Zoom Loupe & Properties Transport (`tanova-ui/src/{overlay.rs,properties.rs}`):** Added draggable per-track center handles, pattern/search corner handles with live pre-round-trip feedback, motion-path trails, keyframe dots, a clamped-UV 120 px magnified pixel loupe while dragging centers, and pointer grab-offset preservation; added a dedicated Tracker transport (`<<`, `<`, `>`, `>>`, `[Cancel]`, `[Set Ref]`), track table with T/R/S toggles and confidence badges, compact Pattern/Search editors, an export preset ComboBox, status feedback, and `is_tracker_point_knob` hiding of all 36 raw track knobs.

### Fixed

- **Tracking Pipeline, Cache & Export Correctness (`tanova-kernel/src/bus.rs`, `tanova-nodes/src/tracker.rs`, `tanova-app/src/main.rs`):** Tracking commits wrap knob edits in a nested `Batch` for an isolated undo boundary, and cancel-prefix commits invalidate `PlaybackRamCache` so the Viewer cannot reuse frames rendered with the prior transform; layout-only edits such as `MoveNode` no longer abort an active tracking job; export frame collection includes `trackN_ref` keys and cloned Trackers read curves and enable flags from their clone root; the app raises tracking `ProxyScale` across all enabled tracks to keep the pattern half-size at or above 4 proxy pixels, preventing matcher clamp expansion beyond the Viewer box.
- **Viewer Gizmo & Overlay Interaction (`tanova-ui/src/overlay.rs`):** Live drag values update crosshair, pattern, and search geometry before the kernel round-trip; releases commit the final pointer position and preserve pointer grab offset on center drags; the loupe center marker follows clamped crop UV bounds; active tracker selection syncs from Properties; Tracker gestures commit in non-coalescing nested `Batch` commands; animated drags update curves while unanimated trail/key-dot axes fall back to base knob values; clones resolve to the clone root so commits target the correct node and undo restores the original.
- **Tracker Properties, Transport & Step Tracking (`tanova-ui/src/properties.rs`, `tanova-app/src/main.rs`):** All 36 raw track knobs are hidden and replaced by the dedicated transport, track table, and compact Pattern/Search editors that fit the 280 px narrow Properties width; `[Set Ref]` is idempotent when already synced and reports status feedback; the export preset ComboBox persists across frames and tooltips explain `Transform` input-format clipping versus `CornerPin2D` full-frame preservation; `TrackCompleted`, `TrackCancelled`, and step tracking advance the playhead to the landed frame so consecutive `>`/`<` steps continue from the tracked position, and tracking keyframe commits remain dirty and undoable.

### Known Issues & Limitations

- ZNCC tracking runs on CPU per frame with a fixed 4-track layout, single scalar channel matching (`luminance`, `red`, `green`, or `blue`), and no GPU ZNCC compute shader; large search apertures use a two-level pyramid, but CPU cost still scales with search area and enabled tracks.
- No planar tracking, occlusion/drift recovery, automatic pattern re-anchoring beyond `keyframe`/`every_frame`, or 3D camera solve; corner-pin modes solve a four-point homography and fall back to similarity when fewer than four points are valid or the quad is collinear/singular.
- `Transform` export bakes similarity motion and clips at the input format bounds, while `CornerPin2D` export preserves the full frame via corner-pin curves; exports bake only at the union of existing enabled-track `trackN`/`trackN_ref` keys (or the current frame when no keys exist), and per-track `_confidence` is a scalar last-frame value rather than an animated curve.
- Raw track point, aperture, TRS, and confidence knobs are hidden from the generic Properties grid and edited through the dedicated Tracker inspector and Viewer gizmos; live expression knob linking beyond `.tnv`/TCL expressions and baked `Transform`/`CornerPin2D` curves is not included.

### Tests

- Added engine tests covering integer and fractional subpixel ZNCC tracking precision (`< 0.12 px`), gain/offset invariance, HDR pedestal precision, two-level pyramid large offsets, flat-patch low confidence at the initial guess, non-finite coordinate rejection, and unreadable GPU-resident tile error propagation; solver tests cover single-point translation, two-point rotation + scale, mixed T/R/S flags, corner-pin round-trip identity, and collinear fallback.
- Added Tracker node tests for default knobs, full `.tnv`/`.nk` serialization, zero-copy `none` passthrough, upstream context forwarding, proxy-scaled tracks, CPU/GPU match-move/stabilize warps, corner-pin AOV preservation, all four export kinds matching the Tracker node output, rotation unwrapping across a half turn, and the 45-cartridge registry assertion.
- Added kernel/app/UI tests for background tracking and single-undo export, `StepForward`/`StepBackward` frame planning, tracker transport/export/cancel/Set Ref request draining, all 36 hidden track knobs and 280 px narrow layout, T/R/S checkbox edits, clone-root overlay behavior, live center/pattern drag previews, unkeyed versus animated drag reference syncing, pattern/search clamping, and loupe UV mapping; `1001` workspace tests passed with `0` failed and Linux + Windows CI green.

### Milestone 56 - GPU Defocus, GPU Higher-Order Spatial Filters & Cooperative Mid-Encode EXR Cancel

GPU Defocus, all-filter GPU spatial resampling for Transform and CornerPin2D, and cooperative mid-encode cancellation for EXR and still exports.

### Added

- **GPU `Defocus` (`DEFOCUS_WGSL`, `tanova-render/src/{shader.rs,ops.rs,lib.rs}`, `tanova-nodes/src/defocus.rs`):** Added batched GPU elliptical disk convolution (`DefocusParams`, `GpuComputeEngine::defocus_tiles`, `defocus_raster_with_roi_and_gpu`) wired into `DefocusNode` via `ctx.gpu()`, with exact CPU-matched `f64` normalization, TDR-safe chunk caps (`<= 2` tiles/submit for `apron > 12`, `<= 4` for `apron > 6`), bounded per-chunk host gather, uniform tile and implicit opaque-alpha fast paths, zero-copy non-RGBA AOV passthrough, and automatic CPU fallback.
- **GPU Higher-Order Spatial Filters (`TRANSFORM_WGSL`, `tanova-render/src/{shader.rs,ops.rs,lib.rs}`, `tanova-nodes/src/{transform.rs,corner_pin.rs}`):** Extended `TransformParams` (`with_filter` packing filter code in `input_size[2]` with `0 = Bilinear` backwards compatibility) and `TRANSFORM_WGSL` to support all 5 `SampleFilter` modes (`Impulse`, `Bilinear`, `Cubic` Catmull-Rom, `Mitchell`-Netravali, and `Lanczos4` 8x8 windowed sinc with 4-tile TDR cap) using Rust-matching half-away-from-zero rounding, normalized separable taps, clamped alpha against negative-lobe ringing, and unclamped linear HDR RGB. Routed all filters in `TransformNode` to GPU and added `perspective_warp_raster_with_gpu` for `CornerPin2D` with lazy source tile access, bounded gather budgets, zero-copy AOV passthrough, and horizon-aware CPU fallback.
- **Cooperative Mid-Encode EXR & Still Cancellation (`tanova-io/src/{exr.rs,image_io.rs,lib.rs}`, `tanova-kernel/src/{types.rs,bus.rs}`, `tanova-nodes/src/write.rs`):** Threaded `WriteCancelFlag` through `ActiveWriteJob` and `Write` into `write_exr_with_options_and_cancel` and `write_image_to_path_with_options_and_cancel`, adding row-stride cancel checks, chunked half-float conversion checks, and `CancellableSeekWriter` using a dedicated `WriteCancelledError` (`io::ErrorKind::Other`, avoiding `std::io::Write::write_all` infinite retries on `ErrorKind::Interrupted`) with RAII `TempFileGuard` cleanup so cancelled exports never leave `.tmp` or partial destination files.

### Fixed

- **Fallible Exporter Reads Before Atomic Rename (`tanova-io/src/{exr.rs,image_io.rs}`):** Switched EXR and PNG/JPEG/TIFF writers from silent-zero `sample`/`sample_rgba` to fallible `try_sample`/`try_sample_rgba` so GPU readback failures abort `Write` with `NodeError` instead of publishing black frames over valid outputs.
- **Safe Temp-File Cleanup Ownership (`tanova-io/src/{exr.rs,image_io.rs}`):** Armed `TempFileGuard` strictly after `OpenOptions::create_new(true).open` succeeds so a collision on a shared output directory can never delete another worker's active temporary file.
- **Typed Write Cancel vs Genuine Error Diagnostics (`tanova-kernel/src/bus.rs`):** Restricted `ActiveWriteJob::tick` to classify only typed `Err(NodeError::Cancelled)` as `WriteOutcome::Cancelled`, preserving genuine exporter failure messages (`WriteFailed`) even when cancellation coincides with an I/O or rename failure.
- **CornerPin2D GPU Precision & Lazy Readback (`tanova-render/src/ops.rs`):** Switched `perspective_warp_raster_with_gpu` from eager source-grid readback to lazy per-tile `try_get` reads (so offscreen warps never trigger unnecessary GPU readbacks), aligned corner-hull/horizon checks with `tile_inverse` pixel centers (`+0.5` / `-0.5`), and preserved world-coordinate `Impulse` half-pixel rounding parity by falling back to CPU when the gathered origin is rebased (`gx0 != 0 || gy0 != 0`).
- **Defocus `mix > 1` Mask Parity & Shader Compile Visibility (`tanova-render/src/{ops.rs,shader.rs}`):** Passed unclamped `op.mix` into `DefocusParams` so GPU matches CPU `(mix * mask).clamp(0.0, 1.0)`, and updated `shared_test_engine()` to return `Result<Option<GpuComputeEngine>, String>` so missing GPU hardware skips parity tests cleanly while shader compilation failures fail CI loudly.
- **Viewer ROI Revision & Wipe Error Cleanup (`tanova-kernel/src/bus.rs`, `tanova-ui/src/viewer.rs`, `tanova-render/src/chroma_key_raster.rs`):** Advanced `graph_revision` on `KernelMessage::TriggerRender` (pending media ready) and `KernelMessage::RouteNukeViewer` (Viewer 2 active-ROI invalidation), cleared `wipe_readback_error` inside `ViewerPanel::clear_wipe()`, and fixed the ChromaKey mask readback regression test to use a readable plate so plate failure cannot preempt mask failure.

### Known Issues & Limitations

- `CornerPin2D` falls back to CPU on individual tiles that cross the perspective horizon (`w <= 1e-6`), exceed the per-tile source gather budget (`4 Mi` pixels or device storage binding limits), or use `SampleFilter::Impulse` with a non-zero rebased gather origin (`gx0 != 0 || gy0 != 0`).
- `Defocus` GPU convolution supports radii up to `24` pixels with TDR-safe chunk limits (`2` tiles/submit for `apron > 12`, `4` tiles/submit for `apron > 6`); `Lanczos4` batches are capped at `4` tiles/submit.
- `Write` cancellation is cooperative across scanline gathering, `f16` conversion chunks, and `CancellableSeekWriter` write/flush/seek calls; an already-started compression block inside the `exr` or `image` encoder finishes its current buffer chunk before the next write check aborts.
- Remaining non-exporter zero-on-error GPU readback consumers (`Roto` cutout dense multiply and `Keyer` CPU scalar fallback) and `FrameNotification` producing-frame timestamp binding for out-of-order partial-ROI scrubbing remain tracked for pre-`v1.0.0` hardening.

### Tests

- Added GPU-vs-CPU parity tests for anamorphic `Defocus` (`aspect = 1.8`, `mix > 1` + mask, ROI, missing alpha, zero-copy AOV), all 5 `SampleFilter` modes across `TransformParams`/`TransformNode`/`perspective_warp_raster_with_gpu` (including HDR/negative RGB, alpha clamping, invalid filter rejection, horizon fallback, lazy offscreen readback, and half-pixel `Impulse` rounding), mid-encode EXR/PNG cancellation, unreadable GPU-resident export failure, and simultaneous cancel + exporter failure diagnostics (`958` passed, `0` failed across 28 test suites; Linux + Windows CI green).

### Milestone 55 - Batched GPU Tile Dispatches, TileStorage::GpuResident & Expanded ROI / Smart Fit

Batched GPU tile dispatches, zero-readback GPU tile chaining, expanded ROI culling with Smart Fit, 4K Viewer smoothness, and UI polish.

### Added

- **Batched GPU Tile Dispatches (`tanova-render/src/{shader.rs,ops.rs}`, `tanova-nodes/src/{blur.rs,glow.rs,transform.rs}`):** Batched `Grade`, `Merge2`, `Blur`, `Glow`, and bilinear `Transform` dense tiles into single `CommandEncoder` / `queue.submit` / staging readback chunks respecting device buffer/binding alignment and limits, preserving uniform fast paths, CPU fallback, and exact parity.
- **`TileStorage::GpuResident` Zero-Readback Chaining (`tanova-render/src/{tile.rs,shader.rs,ops.rs,lib.rs}`):** Added `GpuResidentRgba` (erased behind an internal `Send + Sync` backend trait) with `OnceLock` lazy CPU readback and `MemoryGovernor` permit accounting, keeping chained `Grade` and `Merge2` tiles resident on GPU with zero intermediate CPU roundtrips.
- **Expanded ROI Culling, Smart `Fit` & 4K Viewer Smoothness (`tanova-nodes/src/{color_correct.rs,constant.rs,checkerboard.rs,transform.rs}`, `tanova-kernel/src/bus.rs`, `tanova-ui/src/{viewer.rs,canvas.rs}`, `tanova-app/src/main.rs`):** Expanded `ViewportRoi` culling to `ColorCorrect`, `Constant`, and `Transform` (with Transform ROI tile culling, identity fast-path bypass for no-op transforms, and auto-center on connected spawn using upstream `format_width`/`format_height` with project-format fallback), added a 75% Smart `Fit` area threshold, stamped authoritative `FrameNotification.viewport_roi` for both `1V` and `2V` progressive partial-ROI texture uploads, added pre-paint pan/zoom navigation, `Nearest` mag / `Linear` min texture filtering, throttled in-flight-safe live pan ROI dispatch, parallel row-template `CheckerBoard2`, and parallel direct-slice `ColorCorrect` with `gamma == 1.0` `powf` bypass.
- **UI Polish (`tanova-ui/src/{canvas.rs,viewer.rs}`):** Added interactive `StickyNote` corner/edge resize handles (`bdwidth`/`bdheight`) with UTF-8 line wrapping, fixed compact `2V` Viewer toolbar `[Bind]` wrapping at `475 px`, and fit the compact `1V` Viewer toolbar (`Proxy:`/`Overlays` layout) at `960 px` and `600 px` without clipping or wrapping.

### Fixed

- **Fallible GPU-Resident Readbacks & Memory Accounting (`tanova-render/src/{tile.rs,ops.rs,chroma_key_raster.rs}`, `tanova-nodes/src/{blur.rs,glow.rs,transform.rs}`, `tanova-ui/src/viewer.rs`):** Replaced silent zero-on-error readback caching with fallible `GpuResidentRgba` readback (`cached_planes` / `try_ensure_cpu_readable` / `try_channel_slice`) and `TileBuffer::try_get` / `try_as_dense_slice` / `Raster2D::try_sample*` propagation across `Blur`, `Glow`, `Transform`, `Merge2`, `ChromaKey`, and `Viewer` (reserving `MemoryGovernor` permits on persistent CPU readback caches, keeping primary and wipe readback errors distinct from kernel `active_error`, and clearing readback errors after successful retries).
- **Authoritative Viewer ROI & Revision Invalidation (`tanova-kernel/src/bus.rs`, `tanova-ui/src/viewer.rs`, `tanova-app/src/main.rs`):** Stamped kernel-authoritative `graph_revision` on `FrameNotification` (excluding layout-only commands from viewer invalidation), preserved exterior pixels during partial ROI uploads without reporting missing-tile probe values, and bounded host input gathering alongside GPU dispatch in `Blur`, `Merge2`, and `Transform`.
- **Node ROI, Mask & UI Edge Cases (`tanova-nodes/src/{constant.rs,st_map.rs}`, `tanova-render/src/ops.rs`, `tanova-ui/src/canvas.rs`):** Remapped viewport ROI into each input format before `Constant` culling, applied ROI reference height in `STMap`, preserved zero for absent in-bounds mask tiles in `Defocus`, kept covered `StickyNote` resize handles behind foreground nodes, and stabilized Windows folder-move test assertions.

### Known Issues & Limitations

- `TileStorage::GpuResident` zero-readback chaining currently accelerates chained `Grade` and `Merge2` passes; spatial nodes (`Blur`, `Glow`, `Defocus`, `Transform`, `CornerPin2D`) still gather host-padded tiles before GPU dispatch.
- Connected `Transform` auto-center derives upstream dimensions from `format_width`/`format_height` knobs and falls back to project format when wired directly to a `Read` node without format knobs.
- Deferred post-M54/M55 backlog items remain open for pre-`v1.0.0` hardening: multi-desktop shared recovery-directory slot/claim races, rapid optimistic canvas splice replay divergence under delayed kernel acknowledgements, completed Dope Sheet Roto commit coalescing within `400 ms`, duplicate `ConnectEdge` no-op acknowledgement, pre-multiply overflow guard for extreme HDR `safe_repremult` in WGSL, and inactive empty-channel curve fallback preservation on RGB master edits.

### Tests

- Added GPU batching parity tests across chunk boundaries, `GpuResident` chaining and readback-failure propagation tests, `ViewportRoi` partial-upload and `graph_revision` invalidation tests, `Transform` ROI/auto-center and `StickyNote`/toolbar layout tests, and cross-platform Linux + Windows CI verification.

### Milestone 54C - Forward-Safe Schema v2, Central Animation Keymap, Stretch Box & Dope Sheet Copy/Paste

Forward-safe conditional `tanova_schema 2` feature manifests, isolated schema-2 crash-recovery snapshots, centralized animation shortcut routing, Curve Editor stretch-box retiming, Dope Sheet keyframe copy/paste, and cross-workflow round-trip verification.

### Added

- **Conditional `tanova_schema 2` & `tanova_features` Manifest (`tanova-kernel/src/dag.rs`, `tanova-parse/src/nk_stack.rs`, `tanova-app/src/main.rs`):** Standard projects remain `# tanova_schema 1` for backward compatibility, while projects using non-default `Grade.channels` (including live channel expressions) or weighted Bezier curve handles emit `# tanova_schema 2` with conditional `# tanova_features` tokens (`grade_channels` for non-default `Grade.channels`, `weighted_bezier` for weighted handles, or `# tanova_features grade_channels weighted_bezier` when both are used) and reject unknown future schema features cleanly. Schema-2 crash-recovery autosaves write to an isolated `autosave_v2.tnv` snapshot so rolling back to an older binary cannot delete newer unsaved work; concurrent schema-1 sessions whose canonical `autosave.tnv` slot is occupied isolate into `autosave_v1_<pid>.tnv` (recoverable in current Tanova or by opening directly and saving as).
- **Centralized `KeymapRegistry` & Shortcut Isolation (`tanova-ui/src/{keymap.rs,lib.rs,curve_editor.rs,dope_sheet.rs}`, `tanova-app/src/main.rs`):** Unified `Standard` and `Spline` animation keymaps with zero intra-context collisions, kept `Ctrl+S` saving while hovering Curve Editor and Dope Sheet, blocked plain `S` from opening Project Settings over animation panels, wired `Reverse (R)` shortcut consumption, and isolated Dope Sheet `Ctrl+C` / `Ctrl+V` from the Node Graph clipboard.
- **Curve Editor Stretch Box & Gesture Safety (`tanova-ui/src/curve_editor.rs`):** Added a top translucent stretch bracket with left/right resize grips (with horizontal resize cursor and key/handle hit priority) for proportional range stretching with inverse slope scaling (`slope / scale`), weight preservation, zero-undo return-to-origin restore, full gesture cancellation cleanup, and safe Reverse selection/interpolation handling.
- **Dope Sheet Keyframe Copy/Paste & Roto Collision Priority (`tanova-ui/src/dope_sheet.rs`, `tanova-render/src/roto.rs`, `tanova-app/src/main.rs`):** Added playhead-relative Copy/Paste for numeric curves (initializing missing channels when pasting onto reset knobs) and animated Roto shapes in one atomic Undo batch, cleared project-bound Dope Sheet clipboard state on script replacement, and partitioned Roto index retiming so moved keys win collisions in both directions without disturbing unrelated stationary keys.

### Milestone 54B - Collapsible Dope Sheet Node Span Bars, Curve Editor Ease/Reverse/All & Animation Keys Preset

Collapsible Dope Sheet node headers with direct span-bar slipping, Curve Editor `Ease` weight controls, `Reverse` timing flip, `All` multi-node curve view, and workstation-local `Animation Keys` (`Standard` / `Spline`) preset.

### Added

- **Collapsible Dope Sheet Node Span Bars (`tanova-ui/src/dope_sheet.rs`, `tanova-render/src/roto.rs`):** Added collapsible node rows displaying full-node span bars that slide all child numeric and Roto keyframes in a single Undo batch, plus subframe-preserving numeric retiming and index-based Roto key retiming.
- **Curve Editor `Ease`, `Reverse` & `All` Mode (`tanova-ui/src/curve_editor.rs`):** Added numeric `In`/`Out` Bezier handle weight strip with blur/Enter atomic Undo commits, multi-key `Reverse` mirroring timing, slopes, weights, and segment interpolation, and `All` mode to inspect curves across the entire graph.
- **Workstation `Animation Keys` Preference (`tanova-io/src/preferences.rs`, `tanova-app/src/main.rs`):** Added local `Standard` and `Spline` animation keymap presets in Preferences (`Ctrl+,`), decoupled from `.tnv` project files and verified by the cross-workflow bit-identical round-trip contract test.

### Milestone 54 - Dope Sheet Tab, Roto Key Visibility & Weighted Cubic Bezier Handles

Weighted cubic Bezier curve evaluation with `u`/`v` TCL round-trip, an interactive Dope Sheet tab spanning numeric and Roto shape keys, safe Roto key deletion, and live preview commits.

### Added

- **Weighted Cubic Bezier Curve Math & TCL Round-Trip (`tanova-kernel/src/types.rs`, `tanova-parse/src/curve.rs`, `tanova-ui/src/curve_editor.rs`):** Added optional `in_weight` / `out_weight` (`0.01..=0.98`, default unweighted Hermite `1/3`) to `Keyframe`, safeguarded Newton-Raphson + bisection weighted cubic Bezier evaluation (keeping unweighted curves bit-identical), lossless `u<in_weight>` / `v<out_weight>` TCL round-trip tokens, draggable weighted tangent handles with `WIn`/`WOut` telemetry in `CurveEditorPanel`, and `Auto (Z)` weight reset.
- **Interactive `Dope Sheet` Tab & Roto Key Visibility (`tanova-ui/src/{dope_sheet.rs,lib.rs}`, `tanova-render/src/roto.rs`, `tanova-kernel/src/bus.rs`, `tanova-app/src/main.rs`):** Upgraded the bottom dock to 3 tabs (`Node Graph` | `Curve Editor` | `Dope Sheet`) surfacing both numeric `[K]` curves and animated `Roto` shape keys (`[Add]` / `[Hole]`) in one reload-stable timeline grid with `All` / `Selected` filtering, top `All Keys` summary row, ruler scrubbing, wheel zoom + pan + `Fit (F)`, high-contrast selected diamond highlights + row tinting, track-label click selection, marquee + `Shift` multi-select, direct summary & track key sliding, range-bracket proportional stretch/scale, and safe Roto key deletion (preserving remaining keys and shape geometry). Added coalesced non-undoable `KernelMessage::PreviewKnob` for 60 FPS live `Roto` retime previews paired with single-step atomic `UndoableCommand::Batch` commits on release.

### Tests

- Added focused Dope Sheet tests for numeric + Roto track collection/filtering, summary and track drag retiming with live previews and one atomic undo batch, reload-stable track ordering, safe Roto key deletion animation state, scale retiming, and app-level tab/undo integration; added Curve Editor weighted-handle drag and TCL round-trip coverage.
- All 8 verification gates green (`cargo fmt --check`, both clippy passes, targeted crate tests, workspace tests, CLI and app headless checks, release build).

### Milestone 53 - Compositor UX Parity & Viewer Accuracy

Inline auto-splicing on node spawn, Grade master slider plus R/G/B/A vector channel split toggle and channels mode, and opaque RGB default Viewer vs RGBA checkerboard.

### Added

- **Inline Auto-Splicing on Node Spawn (`tanova-ui/src/canvas.rs`, `tanova-app/src/main.rs`):** Extended automatic inline pipe-splicing from Dot/Blur to all main-trunk processing nodes (`input_port_count >= 1 && has_output_port`), connecting both `in` and `out` into the selected node's outgoing wire and shifting overlapping downstream nodes cleanly in one atomic Undo batch (while preserving CornerPin2D format stamping, BackdropNode wrapping, Roto workflows, and unconnected source spawning).
- **Grade Single Master Slider, Vector R/G/B/A Split Toggle & channels Mode (`tanova-ui/src/properties.rs`, `tanova-nodes/src/grade.rs`, `tanova-render/src/ops.rs`, `tanova-render/src/shader.rs`, `tanova-render/src/lib.rs`):** Added `GradeChannels` (`rgb` default, `rgba`, `alpha`) across CPU and `GRADE_WGSL` (packed in `GradeParams.flags[3]` with zero buffer-size change) and exposed `Grade.channels` on the Settings tab with backward-compatible `.tnv`/`.nk` serialization. Collapsed Grade's 7 uniform grading knobs (`blackpoint`, `whitepoint`, `lift`, `gain`, `multiply`, `offset`, `gamma`) by default into a single linked master slider for neutral exposure adjustments without color shift, paired with a framed 18x18 pure-vector R/G/B/A 4-bar icon button right after the swatch to unfold/collapse per-channel R G B A controls (auto-unfolding when RGB channels differ).
- **Opaque RGB Default Viewer vs RGBA Checkerboard Mode (`tanova-render/src/tile.rs`, `tanova-ui/src/viewer.rs`, `tanova-app/src/main.rs`):** Added `ViewerChannel::Rgb` as the new default Viewer mode (opaque alpha 255 over solid dark background) so un-premultiplied Keyer alpha channels no longer bleed checkerboard through dark image regions before Premult is applied. Kept RGBA checkerboard transparency inspection right beside RGB RGBA R G B A in both 1V and 2V toolbars, with R/G/B/A solo hotkeys toggling back to RGB.

### Tests

- All 8 verification gates green (`cargo fmt --check`, both clippy passes, targeted crate tests, workspace tests, CLI and app headless checks, release build).

## [0.8.7] - 2026-12-19

**Live Expressions, Daily FX Nodes, Vector Text, Merge2 AOVs, and Viewer Scopes**

### Milestone 52 - Viewer Scopes & Viewer AOV Layer Selector

**Zero-idle-cost Viewer Scopes (Histogram, Waveform, RGB Parade, Vectorscope) plus an automatic Viewer AOV layer selector that feeds live scope analysis.**

### Added

- **Pure Viewer Scopes engine (`tanova-render/src/scopes.rs`):** Stride-capped sampling (`<= 262,144` samples/frame) with O(1) uniform-tile fast paths for `Histogram` (256-bin RGB + Luma, linear/log), `Waveform` (`256x128` Luma IRE trace), `RgbParade` (`258x128` R/G/B columns), and `Vectorscope` (`256x256` Rec.709 Cb/Cr trace with neutral-center-excluded normalization, luminous hue reconstruction, and exact `R/Y/G/C/B/M` target projection), plus clipping (`Clip <0` / `Clip >1`) and mean luma readouts.
- **Zero-idle-cost `ScopesPanel` (`tanova-ui/src/scope.rs`):** Resizable left dock toggled from the top toolbar (`Scopes` next to `Props`), closed by default with zero startup cost, keyed by `(frame_epoch, raster_ptr, effective_layer, settings)` so idle repaints perform zero work, reusing `TextureHandle::set` on matching dimensions, and releasing all GPU textures and CPU buffers immediately on close (`release_resources()`). Supports `View LUT` sync or manual `Linear`/`sRGB`/`Rec.709` transfer, `Log` histogram, and trace `Gain` (`0.25..=4.0`).
- **Viewer AOV layer selector (`tanova-ui/src/viewer.rs`):** Automatic AOV layer discovery (`rgba`, `depth.Z`, grouped multi-channel custom layers like `spec`, standalone custom channels) shown in the Viewer toolbar whenever non-RGBA layers exist, feeding the active AOV layer through Viewer exposure/gamma/channel-solo, pixel probe HUD, and live Scopes analysis with safe RGBA fallback when switching to nodes without that layer.

### Milestone 51 - Text Vector Typography, Font Browser & Merge2 AOV Routing

**Smooth vector typography for Text with preset and file font selection plus an in-app font browser, crisp deterministic bitmap fallback, and multi-layer AOV routing for Merge2 `also_merge`.**

### Added

- **`Text` vector typography (`tanova-nodes/src/text.rs`, `Cargo.toml`, `tanova-nodes/Cargo.toml`):** Added `ab_glyph`-backed TrueType/OpenType rendering with smooth antialiased coverage, proportional glyph advances, upright multi-line layout, backing box, drop shadow, and optional masked inline compositing. The `font` knob selects `sans`, `serif`, `mono`, or `bitmap` presets that probe common system font locations, while `font_file` accepts an explicit font path resolved relative to the project directory. Unknown presets fall back to `sans`, and missing or malformed font files report `NodeError::InvalidKnob`. Parsed fonts are kept in a bounded 16-entry `(path, size, mtime)` cache and contribute to the evaluation cache salt. The embedded 5x7 `bitmap` font remains as a crisp deterministic path and minimal-system fallback, preserving non-RGBA AOV planes in inline mode.
- **Properties and font browser (`tanova-ui/src/properties.rs`, `tanova-app/src/main.rs`):** `Text.font`, `anchor`, `align`, and `output` render as dropdowns, Text float ranges and `Controls`/`Settings` tab placement follow the inspector layout, and `font_file` exposes a second-row `Browse...` button that stays inside the card width. The app adds a `TrueType / OpenType font` modal with extension filtering, path validation, project-relative storage, and undoable `font_file` updates.
- **`Merge2` `also_merge` AOV routing (`tanova-nodes/src/merge.rs`, `tanova-render/src/ops.rs`):** Added an `also_merge` text knob accepting `none`/`rgba` (default legacy behavior), `all`, or a comma-separated list of layer or channel names. Exact custom names, layer prefixes (for example `spec` matching `spec.R`), and `depth`/`depth.Z`/`z` aliases select non-RGBA channels; disjoint planes pass through by `Arc` clone, while shared planes respect the merge operation, mask, and mix. Non-default `also_merge` values serialize to `.nk` and round-trip through the parser.

### Tests

- Pinned `font "bitmap"` in Text golden and CLI scripts for deterministic pixel output, expanded `.tnv`/`.nk` round-trip coverage for `font`/`font_file` and `also_merge`, and added vector-vs-bitmap, invalid-font, relative-path/cache-salt, AOV preservation, `also_merge` routing, UI layout/dropdown, and font-browser modal tests.
- All 8 verification gates green (`cargo fmt --check`, both clippy passes, targeted crate tests, workspace tests, CLI and app headless checks, release build).

### Milestone 50 - Daily FX Nodes (Noise, Grain, HueShift, STMap) & Categorized Spawn Menus

**Deterministic procedural Noise, film/sensor Grain, HDR-safe HueShift grading, UV-warping STMap, categorized category-grouped spawn submenus, and hot-loop tile optimizations for interactive 1080p playback.**

### Added

- **`Noise` cartridge (`tanova-nodes/src/noise.rs`):** Dual-mode generator — standalone project-format source (inherits `Root`/`SetProjectSettings` resolution) and inline masked overlay on a wired plate. Deterministic SplitMix64 3D lattice noise with `fbm`, `turbulence`, and `cellular` types; `zoffset`, proxy-invariant `size`, `octaves`, `lacunarity`, `gain`, `gamma`; tint `color`/`bg_color`; `output` modes (`rgba`, `rgb`, `alpha`); `replace` / `Over` blending; optional port-1 `M` mask with `invert_mask`; `format_width`/`format_height` knobs on the Settings tab. Per-row lattice precompute and uniform-color collapse (`color == bg_color`) keep tile evaluation fast.
- **`Grain` cartridge (`tanova-nodes/src/grain.rs`):** Deterministic zero-mean film/sensor grain keyed by seed, quantized frame time, world pixel coordinates, and channel. Trademark-free stock presets (`custom`, `fine_100`, `medium_250`, `coarse_500`, `digital_sensor`); `animate`, proxy-scaled `size`; master `intensity` + red/green/blue channel intensities; `saturation`; luminance zone controls (`shadows`/`midtones`/`highlights`/`black_level`); `apply_only_through_alpha`; optional port-1 `M` mask with `invert_mask`; alpha gating and non-RGBA AOV plane preservation.
- **`HueShift` cartridge (`tanova-nodes/src/hue_shift.rs`):** HDR-safe and negative-gamut-safe HSV grading in linear RGBA. Global (`all`) and selective (`target_hue` + `hue_width` wedge + `hue_softness` smoothstep + `min_saturation`) modes; `hue_rotation`, `saturation`, `brightness`; `unpremult`; optional port-1 `M` mask with `invert_mask`; direct per-tile hot loops.
- **`STMap` cartridge (`tanova-nodes/src/st_map.rs`):** 3-port UV remapper (`src`, `uv`, `M`) with pixel-center accuracy; `rg`/`ba` UV channels; `flip_v`; `unpremult_uv`; all 5 `SampleFilter` modes (`impulse`, `bilinear`, `cubic`, `mitchell`, `lanczos4`); `black`/`clamp`/`repeat`/`mirror` edge modes; non-clipped upstream ROI evaluation; graceful passthrough when `uv` is unwired; preserved missing-alpha and `outside_value` invariants. Cached 4-channel `SrcSampler` tile lookups eliminate per-pixel `HashMap` lookups for interactive 1672x941 / 1080p spawn-drag playback.
- **Categorized spawn submenus (`tanova-ui/src/canvas.rs`, `tanova-app/src/main.rs`):** Unified category-grouped submenus for both canvas right-click `"Add node"` and the top `"+ Add Node"` toolbar button (`I/O`, `Color`, `Merge`, `Filter`, `Transform`, `Viewer`, `Keyer`, `Util`, `All`), derived from `spawnable_kinds(workflow)` — no invented kinds. Prevents off-screen menu overflow as the registry grows. Tab quick-search unchanged.
- **Hot-loop tile optimizations:** Direct per-tile `TileBuffer` reads in `STMap`, `HueShift`, and `Grain` replace per-pixel `Raster2D::sample_rgba`/`mask_value` HashMap lookups; `Noise` per-row lattice precompute and uniform-color collapse. Output is bit-for-bit pixel-identical to pre-optimization math.

### Tests

- 42-node `.nk`/`.tnv` round-trip suite, `nk_golden_pixel_diff` golden pixel-diff coverage for the Noise/HueShift/Grain/STMap pipeline, CLI headless render parity, and `spawnable_kind_groups` unit tests covering category coverage and `StickyNote` under `Util`.
- All 8 verification gates green (`cargo fmt --check`, `cargo clippy -- -D warnings`, strict unwrap/expect/panic/unreachable/todo lint, `cargo test --workspace`, `tanova-cli --check-headless`, `tanova-app --check-headless`, release build).

### Milestone 49 - Live Per-Frame Expressions, Linked Node Cloning & Save Overwrite Protection

**Pure TCL expression evaluation, Properties expression editing, synchronized node clones, and safe Save / Save As overwrite handling**

### Added

- **Pure TCL Expression Evaluator (`tanova-kernel/src/expr.rs`):** Moved expression evaluation into the kernel with `sin`, `cos`, `tan`, `abs`, `floor`, `ceil`, `round`, `sqrt`, `min`, `max`, `pow`, `clamp`, `lerp`, `[frame]`, `[value Node.knob]`, and `[getenv VAR]`, cycle-safe per-frame resolution, cross-node cache invalidation, and CLI headless render parity.
- **Properties Expression Editing & Error Reporting (`tanova-ui/src/properties.rs`, `tanova-ui/src/canvas.rs`, `tanova-app/src/main.rs`):** Added the inline `=` expression editor, an `=` canvas badge, live errors through `KernelEvent::NodeErrors`, and backward-compatible `.tnv` / `.nk` double-braced expression round-trip (`{{expr}}` / `{{=text}}`).
- **Linked Node Cloning (`tanova-app/src/main.rs`, `tanova-kernel/src/dag.rs`):** Added `Alt+K` and node context-menu cloning with a `CLONE` badge, synchronized root parameter editing, `Unlink` value freeze, `tanova_clone $N<index>` `.tnv` serialization, and full clipboard (`Ctrl+C` / `Ctrl+V`) round-trip with single-step undo.
- **Save / Save As Overwrite Protection (`tanova-app/src/main.rs`):** Added the `"Replace Existing File?"` confirmation modal protecting different existing `.tnv` / `.nk` files and reporting directories as validation errors, while keeping direct `Ctrl+S` on the active project prompt-free.

### Tests

- Added end-to-end expression and clone clipboard/save round-trip tests plus overwrite confirmation coverage for untitled saves, Save As onto another existing project, same-file saves, Cancel/Escape preservation, and directory validation.

### Milestone 48 - Script, Clipboard & Recovery Integrity Hardening

**Full-state clipboard, transactional project open, confirmed autosave, parser diagnostics, and cross-OS path protection**

### Added

- **Full-State Clipboard (`tanova-app/src/main.rs`, `tanova-kernel/src/dag.rs`):** `Ctrl+C` / `Ctrl+V` now captures and restores animated knob curves (`SetKnobCurve`), opaque `Group` inner TCL bodies plus input arity (`SetGroupMetadata`), and custom node names with deterministic collision-safe suffixes, all committed as one atomic undoable batch.
- **Parser Diagnostics (`tanova-parse/src/nk_stack.rs`):** `ParsedScript.warnings` reports undefined `push $VAR`, downgraded `addUserKnob`, and ignored unknown top-level TCL commands without turning valid scripts into load failures. Added Group nesting depth `64` and brace nesting depth `128` limits, plus the `script_integrity` integration suite.
- **Cross-OS Foreign Path Guard (`tanova-io/src/path.rs`, `tanova-kernel/src/dag.rs`):** `is_foreign_or_absolute_path` recognizes host-absolute, Windows drive, UNC, and POSIX spellings; foreign absolute paths are preserved verbatim through project resolution, `Save As` rebasing, and portable formatting instead of being joined or relativized.

### Fixed

- **Transactional `Open` (`tanova-app/src/main.rs`):** Project open now commits the kernel replacement before mutating active session state or deleting recovery snapshots, and honors `parsed.viewer_target`, so a failed open leaves the current session intact.
- **Confirmed Autosave State Machine (`tanova-app/src/main.rs`):** `KernelEvent::AutoSaveFinished` carries generation tracking and a 30 s failure backoff; failed writes keep `autosave_dirty` set and edits made during a save are never dropped.
- **Dry-Run Script Validation (`tanova-parse/src/nk_stack.rs`):** `load_nk_into_dag` validates syntax and limits before mutating the target graph, so malformed scripts cannot leave a partially built DAG.

### Tests

- Added `tanova-parse/tests/script_integrity.rs` covering CRLF scripts, UTF-8 and spaced paths, escaped quotes and backslashes, nested braces, comments, warning capture, malformed rejection, duplicate names, empty scripts, and parse-error isolation; extended clipboard, open, autosave, and path-rebase regression coverage.

### Docs

- Synchronized `ROADMAP.md` with `v0.8.5` / `v0.8.6` release history, the Milestone 47 summary, and the Phase 14-16 pointer to `V1_BUCKET.md` Section 12.

### Milestone 47 — Configurable Roto & Masking Workflows, Feather Range & Inverted Matte Bounds

**Workspace-level Roto workflow presets, `M` mask parity, premultiplied cutout chains, and HDR overflow hardening**

### Added

- **`RotoWorkflowPreset` Workspace Preference (`tanova-io/src/preferences.rs`, `tanova-app/src/main.rs`):**
  - Added a persistent `roto_workflow` preference (`follow_theme` / `merge_branch` / `direct_mask_pin`) stored in `workspace_preferences.txt` and exposed as three pills in the Preferences modal (`Ctrl+,`).
  - `Follow Theme` resolves to `Merge Branch` on Classic/Slate and `Direct Mask Pin` on Midnight at spawn time only, so `.tnv` projects stay portable across themes and machines and workflow state never leaks into saved scripts.

- **`M` Mask Input Ports on `ColorCorrect` and `Invert` (`tanova-ui/src/canvas.rs`):**
  - Exposed the `M` mask input pin and its `M` port label on `ColorCorrect` and `Invert` in the node graph canvas, matching the existing 15 mask-capable nodes so mask routing is consistent everywhere.

- **`Roto` `cutout` Output & Matte `combine` Modes (`tanova-nodes/src/roto.rs`, `tanova-parse/src/nk_stack.rs`):**
  - Added `output = "cutout"`, a premultiplied cutout that multiplies upstream RGB by the local matte and carries the matte in alpha.
  - Added `combine` modes (`replace`, `add`, `subtract`, `intersect`) so chained `Roto` nodes accumulate, subtract, or intersect mattes instead of always replacing.
  - Added workflow-aware auto-wiring on spawn, including atomic `cutout -> alpha` promotion when chaining inline `Roto -> Roto`, and TCL round-trip coverage for `output` and `combine`.

### Fixed

- **`Roto` `feather` Properties Slider Range (`tanova-ui/src/properties.rs`):**
  - Corrected the `feather` slider to `0.0..=64.0` with `0.1` speed to match the renderer's existing `0.0..=64.0` clamp, and removed the unreachable shadowed `0.0..=4.0` branch that capped the UI at `4.0`.

- **Standalone Inverted `Roto` Mask Bounds (`tanova-render/src/{tile,ops}.rs`, `tanova-nodes/src/{roto,copy}.rs`):**
  - Added zero-overhead `ChannelPlane::outside_value` (with `Raster2D::channel_outside_value`) so an inverted standalone `Roto` reports `opacity` outside its own bounding box instead of `0.0`.
  - Wired `outside_value` through `mask_value`, `uniform_mask_value`, `uniform_channel_value`, `gather_rgba_tile`, `gather_mask_tile`, and `Copy`'s uniform source path, covering `Merge2.A`, all 15 `M` mask ports, `Copy`, and CPU/GPU paths.
  - Kept the critical invariant that absent tiles **inside** a bounding box remain `0.0`; `outside_value` only applies to coordinates outside the box under `BlackOutside`, so inverted masks now cover larger plates cleanly without leaking into holes.

- **Extreme-HDR Overflow Hardening (`tanova-render/src/{ops,shader}.rs`):**
  - Made `Average` overflow-safe (`a * 0.5 + b * 0.5`), magnitude-scaled `Hypot` and `Geometric` to avoid `a * a + b * b` / `2.0 * a * b` overflow, and clamped separable blend inputs so quadratic/cubic terms cannot reach `Inf`/`NaN`.
  - Added exact IEEE-754 `is_finite` parity in WGSL via exponent-bit masking (`bitcast<u32>(value) & 0x7f800000u`), matching Rust's `f32::is_finite()` for every `f32` value on CPU and GPU.

### Tests

- Added regression coverage for inverted standalone `Roto` over larger plates through `Merge2` mask and `Grade` `M` blending, `MergeOp::Mask` CPU/GPU `outside_value` parity, `Roto` cutout/combine chains, workflow preset persistence/resolution, and the `feather` slider range.

## [0.8.6] - 2026-12-16

**Windows Light Mode Theme Pinning, Read Sequence/Recovery Hardening & Standalone Roto Mask Bounds**

### Fixed

- **Windows Light Mode Dark-Studio Visuals Pinning (`tanova-app/src/main.rs`, `tanova-ui/src/theme.rs`):**
  - Pinned `egui` to the Dark theme and rebuilt both theme slots from fresh dark visuals with explicit foreground and separator colors, so Windows OS Light Mode no longer leaks charcoal text or bright separators onto dark studio panels.

- **`Read` Numeric Still Detection, Out-of-Range Frame Hold & Error Recovery (`tanova-app/src/main.rs`, `tanova-io/src/path.rs`, `tanova-nodes/src/read.rs`):**
  - Required at least two distinct frames for sequence detection, so a lone still (including numeric-only stems) stays a literal path.
  - Restricted empty-prefix numeric clusters to same-extension, same-padded-width contiguous neighbors and walked gaps up to 10 frames, preventing unrelated date-stamped siblings from stretching `first..last`.
  - Clamped sequence playback to `first..=last` across every `missing_frames` mode (`error`, `black`, `nearest`) while keeping literal paths and in-range missing-frame handling unchanged.
  - Purged cached failed `DiskCache` entries on `[Browse]`, `[Reload]`, and `file` knob edits so stale node errors and viewer banners clear on a clean render.

- **`Roto -> Merge2 (mask)` Standalone Bounds & Shape-Closing UX (`tanova-nodes/src/roto.rs`, `tanova-render/src/roto.rs`, `tanova-ui/src/{overlay,properties}.rs`):**
  - Expanded the standalone `Roto` data window to union closed-shape bounds (with tangent, feather, AA, proxy, and motion-blur padding, clamped safely to `16384`) so shapes outside the default `1920x1080` format are no longer clipped when masking larger plates.
  - Added double-click shape closing for open shapes with at least three points without duplicate vertices, widened the vertex-0 close snap radius to `14 px` with a hover ring, and added open-shape status hints in Properties.

## [0.8.5] - 2026-12-13

**Pre-release Packaging, Desktop Icons & Windows Release Hardening**

### Added

- **Title-Bar App Icon & Desktop Dock Matching (`tanova-app/src/main.rs`, `tanova-app/build.rs`, `packaging/linux/{tanova.desktop,install.sh}`):**
  - Added a crisp `22x22` vector-cropped app icon to the left of the centered `Tanova` title in the custom title bar, sampled from the existing `assets/icons/tanova-256.png` with zero new crates.
  - Set the Wayland `app_id` and `.desktop` `StartupWMClass=tanova` so Linux docks and taskbars match the running window, and hardened `install.sh` with an absolute `Exec=` and `gtk-update-icon-cache` refresh.
  - Added pure-Rust Windows PE `.ico` resource embedding via `tanova-app/build.rs` (no external tooling), so the Windows executable and shortcuts show the Tanova icon.

### Fixed

- **Windows Release Packaging & PE Icon Verification (`.github/workflows/release.yml`, `scripts/package-windows.ps1`, `packaging/windows/tanova.iss`):**
  - Hardened the Windows package pipeline to verify the embedded PE icon before publishing and to pass the release version through the installer cleanly.

**Milestone 41 — 4K Stability, `[Reload]`, Atomic Windows Safety, Multi-Part EXR & `.nk` Fidelity**

### Added

- **4K Byte-Budgeted `DiskCache` & Cooperative Retry (`tanova-io/src/disk.rs`):** Added a `512 MiB` default byte budget (`DEFAULT_MAX_DISK_CACHE_BYTES`), LRU recency tracking, cooperative oldest-entry eviction + retry on `NodeError::MemoryExceeded` (preventing 4K sequence loads from turning permanently `Failed` under the 2.0 GiB cap), 2-second transient failure retry cooldown, stale in-flight completion rejection via monotonic request tokens, and `invalidate_path` / `invalidate_matching` APIs.
- **Targeted `[Reload]` Controls for `Read` & `CubeLUT` (`tanova-ui/src/{properties.rs,lib.rs}`, `tanova-nodes/src/{cube_lut.rs,lib.rs}`, `tanova-kernel/src/bus.rs`, `tanova-app/src/main.rs`):** Added a pure-ASCII `Reload` button beside `Browse...` (`MediaReloadRequest`, `KernelMessage::ReloadNode`), `invalidate_cube_lut_path` / `clear_cube_lut_cache`, and targeted downstream invalidation that recovers late/overwritten EXRs and `.cube` LUTs without creating an Undo entry or dirtying the project.
- **Multi-Part EXR Layer Loading & Optional `dataWindow` Overscan (`tanova-io/src/{exr.rs,lib.rs}`):** Upgraded `load_exr` to `read_all_flat_layers_from_file` (importing Parts `1..N` as `DepthZ` or layer-qualified `Channel::Custom("layer.channel")` with zero leaked permits on OOM) and added `ExrLoadOptions` / `load_exr_with_options` with optional `preserve_overscan` preserving negative and extended `dataWindow` pixels.
- **Non-Destructive `.nk` `Group { ... } ... end_group` Preservation (`tanova-kernel/src/{dag.rs,command.rs,bus.rs}`, `tanova-parse/src/nk_stack.rs`):** Captured verbatim nested `Group` bodies on `DagNode.raw_group_body`, preserved them across `Delete` / `Ctrl+Z` Undo snapshots and `Dag::export_to_tcl()`, and validated unclosed `Group` blocks and oversized input counts cleanly.
- **Phase 13 Roadmap (`ROADMAP.md`):** Recorded Phase 13 (`v0.8.5`) Milestones 41–45.

### Changed

- **Direct Atomic File Replacement (`tanova-kernel/src/bus.rs`, `tanova-io/src/{exr.rs,recent.rs}`):** Removed the non-atomic `#[cfg(windows)] remove_file` pre-delete step before `std::fs::rename` across project saves, EXR writes, and recent-project saves so replacement stays single-step atomic on Windows and Unix with zero `unsafe`.
- **Accurate `.nk` Omitted-`inputs` Defaults (`tanova-parse/src/nk_stack.rs`):** Updated `default_input_count` to default 2-pipe combiners (`Merge2`, `Merge`, `Copy`) to `2` inputs when `inputs` is omitted in `.nk` scripts while keeping single-main-pipe masked filters at `1`.

### Fixed

- **Secondary-Layer EXR Bounds Clipping (`tanova-io/src/exr.rs`):** Fixed clipped multi-part loads hiding secondary-layer pixels outside Layer 0's beauty bounds while retaining transparent beauty alpha.
- **Recent-Projects Temp-File Cleanup (`tanova-io/src/recent.rs`):** Cleaned up sibling `.tmp` files on write, flush, or `sync_all` errors in addition to rename errors.
- **Braced `end_group` & Unclosed `Group` Parsing (`tanova-parse/src/nk_stack.rs`):** Fixed `end_group` inside braced knob values and returned clean syntax errors on unclosed `Group` blocks.

### Known issues and limitations

- Direct `std::fs::rename` overwrite behavior on Windows will be verified on `windows-latest` during the `v0.8.5` GitHub Actions release build (verified on Linux locally).
- `Read` currently calls `load_exr` with default clipped display-window bounds (`preserve_overscan: false`); exposing an interactive overscan toggle on `Read` is deferred to a later pass.
- `Group { ... }` blocks are preserved verbatim as passthrough nodes on save/load; entering and editing internal `Group` sub-graphs in the UI is deferred to Phase 14 (`v0.9.0`).

**Milestone 42 — Still-Image I/O & EXR Bit-Depth / Compression**

### Added

- **Still-Image I/O (PNG 8/16-bit, JPEG, 16-bit/Float TIFF) (`tanova-io/src/{image_io.rs,lib.rs,disk.rs}`, `tanova-nodes/src/{read.rs,write.rs}`, `tanova-app/src/main.rs`):** Added `MediaFormat`, `load_image`, `write_image_to_path`, `write_image_to_path_with_exr_options`, and `is_resumable_image` reusing the already-locked `image 0.25.10` (`png`, `jpeg`, `tiff`, zero new fetched crates). Reads preserve 16-bit PNG/TIFF and 32-bit float TIFF precision with Bottom-Left Y-inversion and `MemoryGovernor` permits; atomic writes encode RGBA8 PNG, RGB8 JPEG, and 16-bit RGBA TIFF cleanly.
- **EXR `f16`/`f32` Datatype & Compression Writer (`tanova-io/src/exr.rs`, `tanova-nodes/src/write.rs`, `tanova-ui/src/{properties.rs,render_dialog.rs}`):** Added `ExrDatatype` (`f32` default, `f16` with `±65504.0` finite clamping) and `ExrCompression` (`rle` default, `zip`, `zip1`, `piz`, `dwaa`, `uncompressed`), `write_exr_with_options`, conditional TCL serialization on `Write` (`datatype`, `compression`), Properties dropdowns, and context-aware Render Sequence controls (hidden automatically for non-EXR still outputs).
- **Multi-Format Media Browser & Still-Sequence Resume (`tanova-app/src/main.rs`, `tanova-io/src/image_io.rs`):** Extended Read/Write file browsing to `.exr`, `.png`, `.jpg`/`.jpeg`, and `.tif`/`.tiff` with per-format `Type` labels, still-image sequence auto-detection (`seq.%04d.png`), and `is_resumable_image` resume validation so `Resume (skip existing)` preserves existing valid still frames.
- **CLI Multi-Format & EXR Flag Parity (`tanova-cli/src/main.rs`):** Added format-aware `--out <path>` (`.exr`, `.png`, `.jpg`/`.jpeg`, `.tif`/`.tiff`, `.ppm`/`.pnm`) plus `--exr-datatype` and `--exr-compression` flags honoring target `Write` node knobs and `--colorspace` overrides.

### Changed

- **Unified Multi-Format Loader in `DiskCache` & `Read` (`tanova-io/src/disk.rs`, `tanova-nodes/src/read.rs`):** Switched background `DiskCache` and synchronous `Read` loading from EXR-only `load_exr` to `load_image` so all supported image formats share the same byte-budgeted cache and colorspace pipeline.

### Known issues and limitations

- Still-image resume (`is_resumable_image` for PNG/JPEG/TIFF) validates file presence, non-zero size, and decodable image dimensions rather than full pixel decompression, so mid-file pixel corruption beyond the header is not detected on resume.
- Non-EXR still exports (PNG/JPEG/TIFF) clamp normalized output to `0.0..=1.0` and omit non-RGBA AOVs (use EXR for unclamped HDR float and multi-layer AOVs).

**Milestone 43 — Essential Daily Compositing Nodes (`Copy`, `Erode`, `Keyer`, `EdgeBlur`) & `Tab` Search Navigation**

### Added

- **Four New Daily Compositing Nodes (`32 -> 36` artist-facing nodes; `37` registered cartridges incl. `Dummy`):**
  - **`Copy` (`tanova-nodes/src/copy.rs`):** 2-input channel transfer (`B` base, `A` source, optional `M` mask) supporting `from0` (`alpha`, `red`, `green`, `blue`, `depth.Z`, `black`, `white`, or custom AOVs), `to0` (`alpha`, `red`, `green`, `blue`, `depth.Z`, or custom AOVs), `bbox` (`B`, `union`, `intersection`, `A`), `mix`, and `invert_mask`, with zero-copy `Arc` plane transfer when unmasked at full mix and matching bounds.
  - **`Erode` (`tanova-render/src/matte_ops.rs`, `tanova-nodes/src/erode.rs`):** Tile-parallel standalone matte/channel choke and expand (`filter`, `box`, `gaussian` modes; `alpha` or `rgba` channels; signed fractional `size` `-50..=50` scaled by `ProxyScale`; `mix` + optional `M` mask) with seam-free aprons and zero-copy AOV preservation.
  - **`Keyer` (`tanova-nodes/src/keyer.rs`):** Tile-parallel `luminance`, `saturation`, `red`, `green`, `blue`, `max`, and `min` keyer with Nuke-style 4-point `[range_a, range_b, range_c, range_d]` soft-clip / band-pass control, `invert`, `output` (`alpha` sharing RGB via `Arc` or `rgba`), `mix`, and optional `M` mask.
  - **`EdgeBlur` (`tanova-render/src/matte_ops.rs`, `tanova-nodes/src/edge_blur.rs`):** Tile-parallel alpha-edge blur (`size`, `edge_width`, `edge_mult`, `channels` `rgba`/`rgb`/`alpha`, `mix`, optional `M` mask) that softens alpha borders while bypassing uniform interiors at zero blur cost and preserving sharp interior detail and AOVs.
- **UI & Test Coverage (`tanova-ui/src/{canvas.rs,theme.rs,properties.rs}`, `tanova-nodes/tests/{core_cartridges.rs,hdr_safety.rs}`, `tanova-parse/tests/round_trip_all_nodes.rs`):**
  - Wired all 4 nodes into `+ Add Node` / `Tab` search, pin layouts (`Copy`: `B`/`A`/`M`; `Erode`/`Keyer`/`EdgeBlur`: `in`/`M`), studio categories (`Merge`, `Filter`, `Keyer`), and Properties dropdowns + drag limits.
  - Updated registry count (`37`), HDR finite-output stress tests, and full 36-node `.tnv`/`.nk` round-trip tests.
- **`Tab` Search Keyboard Arrow Navigation (`tanova-ui/src/canvas.rs`):** Added `ArrowUp` / `ArrowDown` row highlighting with wrap-around, auto-scroll, reset on query/category change, and `Enter` spawning of the highlighted result.

### Fixed

- **`Copy` Boundary & Destination Validation (`tanova-nodes/src/copy.rs`):** Rejected blank and constant destinations for `to0`, ensured implicit alpha from `A` is `1.0` inside `A`'s bounds and `0.0` outside even under `ClampToEdge`, and aligned blended copies' raw depth/HDR handling with the zero-copy path.

### Known issues and limitations

- `Erode` and `EdgeBlur` currently run on the tile-parallel CPU engine (`matte_ops.rs`) rather than dedicated WGSL GPU shaders.

**Milestone 44 — Core Daily Workspace (Project Settings (S), Node Rename (N), Viewer A/B Split-Screen Wipe (W)) & Desktop Window/Dock Polish**

### Added

- **Project Settings Dialog (`S` Key, `File -> Project Settings...`, Clickable `frame WxH` Badge) & `Root { ... }` Persistence (`tanova-kernel/src/{dag.rs,bus.rs}`, `tanova-parse/src/nk_stack.rs`, `tanova-app/src/main.rs`):**
  - Added sanitized `ProjectSettings` (`width`, `height`, `first_frame`, `last_frame`, `fps`) on `Dag` and `ParsedScript` with Nuke-compatible `Root { ... }` export (omitted on bare `Dag::new()` for backward compatibility) and clean parsing that restores project format, frame range, and FPS on Open/Recovery without spawning a fake `"Root"` node card on the canvas.
  - Added the Project Settings modal with active-highlighted resolution presets (`256x256`, `1280x720`, `1920x1080`, `2048x1080`, `3840x2160`) and FPS presets (`24`, `25`, `30`, `60`), immediate top-bar `frame WxH` badge updates (plus Viewer dimension comparison tooltip), generator format inheritance, and `NewScript` reset.
- **Node Rename (`N` Key & Properties `Rename` Button) & Custom Titles (`tanova-ui/src/{canvas.rs,properties.rs,viewer.rs,render_dialog.rs}`, `tanova-parse/src/nk_stack.rs`, `tanova-app/src/main.rs`):**
  - Added the Node Rename modal with inline validation (rejecting `#`, numeric-only, invalid chars, and duplicate names) committing via a single atomic undoable `SetKnob` edit.
  - Displayed custom node names across Canvas cards (with `{kind} #{id}` footer), Properties headers (hiding raw `name` from knob rows and excluding it from `Reset`), Viewer toolbar readouts, and Render Sequence node pickers; hardened `.nk`/`.tnv` `name` trimming and empty-name suppression.
- **Viewer A/B Split-Screen Wipe (`W` Over Viewer & `[Wipe]` Toolbar Toggle) (`tanova-kernel/src/bus.rs`, `tanova-ui/src/{viewer.rs,overlay.rs}`, `tanova-app/src/main.rs`):**
  - Added zero-overhead `KernelMessage::SetWipeNode` / `KernelEvent::WipeFrameReady` secondary-slot evaluation (inactive when Wipe is off), interactive 60 FPS GPU-clipped split divider drag (yielding to Transform/Roto handles and blocking Viewer pan during drag), side-aware `[A]` / `[B]` pixel sampler HUD, and Viewer-scoped `W` shortcut isolation (preserving plain `W` spawning `Write` over the Canvas).
- **Desktop Window Chrome, Modal Navigation & Zero-Gap Dock Splitter (`tanova-app/src/main.rs`, `tanova-ui/src/viewer.rs`):**
  - Replaced OS window decorations with a theme-matched centered `Tanova` title bar featuring crisp vector-drawn Minimize, Maximize/Restore, and Close controls, drag/double-click maximize, and 8-edge resize handles.
  - Added `ArrowLeft` / `ArrowRight` / `Tab` + `Enter` keyboard navigation with accent focus ring to the Save Changes confirmation modal.
  - Replaced `egui`'s resizable Properties side-panel drag with a deterministic pre-clamped `6 px` splitter eliminating black gap artifacts on both left and right drags while keeping `220 px` minimum shrink intact.
  - Compacted Viewer toolbar spacing so `Wipe` and `Overlays` remain 100% visible at `1280x720`.

### Fixed

- **Wide-Range Timeline Ruler, Recovery Dirty State & `Root` Fallback (`tanova-app/src/main.rs`, `tanova-parse/src/nk_stack.rs`):** Fixed timeline ruler label overflow on wide imported frame ranges, crash-recovery dirty-state handling, malformed `Root` dimension fallback, and FPS formatting precision.

### Known issues and limitations

- Dual side-by-side Viewer panes (`Viewer 1 | Viewer 2`) and the Properties panel UI/UX overhaul are scheduled next in Milestone 46 prior to the `v0.8.5` release.

**Milestone 45 — Playback Byte Budget, Windows Disk Preflight, `Auto-Align (L)`, `StickyNote` & `NoOp`, and `perf_parity` Speedup**

### Added

- **Utility & Script-Annotation Nodes (`36 -> 38` artist-facing nodes; `39` registered cartridges incl. `Dummy`):**
  - **`StickyNote` (`tanova-nodes/src/sticky_note.rs`, `tanova-ui/src/{canvas.rs,properties.rs}`):** Wire-free annotation card (0 input pins, 0 output pins) with multiline `label`, 6-color palette (`amber`, `slate`, `teal`, `violet`, `green`, `crimson`), `note_font_size` (`9..=36`), clipboard copy/paste, and lossless `.tnv`/`.nk` round-trip escaping.
  - **`NoOp` (`tanova-nodes/src/noop.rs`, `tanova-ui/src/canvas.rs`):** Zero-copy 1-input/1-output passthrough bookmark (`label`, shared `Arc` RGBA + AOV tiles) for organizing pipelines and naming tap points.
- **`Auto-Align / Tidy Selected Nodes (L)` (`tanova-ui/src/canvas.rs`, `tanova-kernel/src/bus.rs`):** Added topological layered auto-alignment via `L` (canvas-scoped, isolated from Curve Editor `L`) and `[Align]` toolbar button, ordering upstream-to-downstream chains and unconnected rows cleanly in place as a single non-coalescing undoable batch.
- **`PlaybackRamCache` Explicit Byte Budget (`tanova-kernel/src/bus.rs`):** Added adaptive byte-budget accounting (`cached_bytes` alongside the 128-frame cap) with LRU byte eviction, oversized single-frame skip protection, and synchronized `PlaybackCacheUpdated` timeline updates on eviction.
- **Safe Windows Disk-Space Preflight (`tanova-io/src/exr.rs`):** Added zero-`unsafe` Windows free-space preflight using `powershell` (`Get-PSDrive` with `CREATE_NO_WINDOW` to prevent console flashes) plus cross-platform drive-letter and output-parsing unit tests mirroring Unix's advisory `Ok(None)` fallback contract.

### Changed

- **`CornerPin2D` Partial-Tile & Filter Hot-Loop Speedup (`tanova-render/src/ops.rs`):** Skipped out-of-bounds pixels on partial edge tiles and eliminated redundant per-pixel heap allocations and tile lookups in `CornerPin2D` warping, cutting `perf_parity` debug runtime by ~45% (`6.92 s -> 3.83 s` in Codex lane; `4.81 s` post-merge) with identical pixel accuracy.

### Fixed

- **Viewer Shortcut Guard for `StickyNote` (`tanova-app/src/main.rs`):** Blocked `1` / `2` Viewer slot assignment when a `StickyNote` is selected so annotation cards cannot overwrite active A/B Viewer bindings.

### Known issues and limitations

- `StickyNote` cards currently use a fixed `72 px` node height, so notes longer than ~3 lines clip at the bottom edge (dynamic note height scheduled alongside Milestone 46 UI/UX polish).
- Windows disk-space preflight uses `powershell` (`Get-PSDrive`) and was validated via source review and cross-platform parsing tests on Linux (UNC network shares return advisory `Ok(None)`).

**Milestone 46 — Dual Side-by-Side Viewers (`Viewer 1 | Viewer 2`), Multi-Node Properties Bin & Auto-Growing `StickyNote`**

### Added

- **Dual Side-by-Side Viewer Panels (`1V` / `2V`, `Viewer 1 | Viewer 2`) (`tanova-kernel/src/bus.rs`, `tanova-ui/src/viewer.rs`, `tanova-app/src/main.rs`):**
  - Added a top-bar `1V` / `2V` toggle and pre-clamped vertical splitter hosting independent `VIEWER 1` and `VIEWER 2` panes above a single shared timeline.
  - Added zero-overhead secondary Viewer evaluation via `KernelHandle::secondary_frames()` (`SetSecondaryViewerNode`, `SetSecondaryViewerRoi`, `SetSecondaryViewerProxy`), delivering Viewer 1 first, reusing Viewer 1's `Arc<Packet>` when target, proxy, and ROI match (e.g., RGB + Alpha inspection of the same node), and performing zero extra evaluations or uploads when Single View is active.
  - Added compact 2-row Dual View toolbars (`630 px` safe), independent per-pane channel (`RGBA`/`R`/`G`/`B`/`A`), display transform, gain/gamma, zoom/pan, proxy, and ROI controls, `[Bind]` / active-pane `1`/`2` routing (excluding `StickyNote` and `BackdropNode`), and single active-pane overlay ownership.

- **Multi-Node Collapsible/Pinned Properties Bin & Responsive 2-Row Headers (`tanova-ui/src/properties.rs`, `tanova-app/src/main.rs`, `tanova-ui/src/canvas.rs`):**
  - Redesigned per-node Properties card headers into 2 responsive rows (colored title bar with `v`/`>` collapse, `Pin` -> accent-filled `Pinned` pill + `1.5 px` accent card border, and `x` close; compact wrapping action strip for `Rename`, `Reset`, `[Bypass (D)]`) so node titles remain readable down to `220 px` width.
  - Added a stacked multi-node Properties Bin (`max_open_cards` stepper `1..=5`, `Clear`, per-card `Reset` backed by cached defaults, canvas double-click re-open after `x`, and automatic `reset_bin()` on `NewScript`/`OpenScript`/recovery).

- **Auto-Growing `StickyNote` Cards & Height-Aware `Auto-Align` (`tanova-ui/src/canvas.rs`):**
  - Upgraded `StickyNote` cards to expand vertically (`72 px..=640 px`) for multiline notes and large `note_font_size` (`9..=36`), keeping hit-testing, selection rim, left accent bar, `#id` footer clearance, and `Auto-Align (L)` layer row pitch synchronized with actual card height.

### Fixed

- **Single-View Toolbar Wrapping at `1280x720` (`tanova-ui/src/viewer.rs`):** Switched the non-compact Viewer toolbar to `ui.horizontal_wrapped` so `Wipe` and `Overlays` never clip past `1280 px`.
- **`StickyNote` Multiline Escaping & Wrapping (`tanova-ui/src/canvas.rs`):** Split raw `StickyNote` labels on `\n` before `printable_node_label` sanitization and added conservative proportional wrapping + galley height headroom so multiline and unbroken strings never collapse to `72 px` or clip against the `#id` footer.

### Known issues and limitations

- `StickyNote` cards no longer stay fixed at `72 px`; dynamic height resolves the M45 fixed-height clipping note (was "notes longer than ~3 lines clip at the bottom edge").
- A dedicated Properties panel layout/ergonomics UX polish pass is planned prior to tagging `v0.8.5` (functional bin and 2-row headers landed in M46; final dock/layout refinement deferred).
- Windows `.exe` installer and binaries are unsigned. SmartScreen may show an unknown-publisher warning on first launch.
- Direct `std::fs::rename` overwrite behavior on Windows will be verified on `windows-latest` during the `v0.8.5` GitHub Actions release build (verified on Linux locally).

**Milestone 46B — Workspace Preferences, Full-Height Collapsible Properties Rail & Responsive Multi-Style Inspector**

### Added

- **Persistent `WorkspacePreferences` & `File -> Preferences...` (`Ctrl+,`) Modal (`tanova-io/src/{recent.rs,preferences.rs,lib.rs}`, `tanova-app/src/main.rs`):**
  - Added atomic line-based `workspace_preferences.txt` persistence alongside `recent_projects.txt` (zero new crates, graceful fallback on corrupt/missing files, legacy key compatibility).
  - Added live Preferences modal (`File -> Preferences...`, `Ctrl+,`, or Properties toolbar gear icon) decoupling active Theme colors from Properties layout: `Follow Theme` (default: `Classic`/`Slate` -> `Stack`, `Midnight` -> `Focus`), `Stack`, `Focus`, and `Custom`, with independent controls for Dock Position (`Full-Height Right Rail` vs. `Bottom-Right Corner`), Card Mode (`Multi-Card Stack` `1..=5` vs. `Single Active + Pinned`), Knob Layout (`Flat List` vs. `Controls | Settings Tabs`), compact flat card styling, and empty `Viewer` card suppression.

- **Full-Height Collapsible Properties Rail & `Props` (`Ctrl+I`) Toggle (`tanova-app/src/main.rs`):**
  - Moved the default Properties dock to a full-height right rail beside both Viewers and Node Graph (retaining `Bottom-Right Corner` as a live Preferences option) and added a far-right top-bar `Props` button (`Ctrl+I`) to fold/restore the rail in one click for full-width Dual Viewers.

- **Compact 1-Row Vector-Icon Card Headers, Quick `Stack` / `Focus` Switcher & `Controls | Settings` Sub-Tabs (`tanova-ui/src/properties.rs`):**
  - Replaced double-row card chrome with a single `26 px` colored title bar featuring double-click title rename and centered vector-painted icons (Collapse chevron, Bypass power symbol, Reset arc, Pin/Pinned pushpin badge + `1.5 px` accent border, and Close `x`).
  - Added a streamlined Properties toolbar with one-click `Stack` / `Focus` style pills (independent of Theme colors), left-to-right `- N +` max-cards stepper (persisting directly to `WorkspacePreferences`), `Clear`, and Preferences gear icon.
  - Added `Single Active + Pinned` focus mode, empty `Viewer` card suppression, compact flat card styling, and `Controls | Settings` sub-tabs for complex multi-knob nodes (while keeping simple `<= 4`-knob nodes tab-free).

### Fixed

- **Responsive Properties & Dual-View Alignment Across Rail Widths (`tanova-ui/src/properties.rs`, `tanova-ui/src/viewer.rs`, `tanova-app/src/main.rs`):**
  - Made color knobs adapt cleanly across rail widths (2×2 RGBA grid at `220 px`, single RGBA line beneath label/swatch at `260–399 px`, full single row at `>= 400 px`), extended alternating row shading edge-to-edge on wide drags, and dynamically capped `egui::Slider` rail width (`(remaining_row_width - 56.0).clamp(48.0, 140.0)`) so `mix` readouts never clip at narrow widths.
  - Synchronized Dual View (`2V`) toolbar heights before drawing either viewport so `VIEWER 1` and `VIEWER 2` canvases stay vertically aligned at every Properties rail width, and tightened `1V` / `2V` toolbars to prevent orphaned wrapping.

### Known issues and limitations

- The Milestone 46 Properties panel UX polish note is resolved — shipped in Milestone 46B.

## [0.8.0] - 2026-12-08

### Added

- **Complete 28-Op `Merge2` (`tanova-render/src/{ops.rs,shader.rs}`, `tanova-nodes/src/merge.rs`, `tanova-ui/src/properties.rs`):**
  - Expanded `MergeOp` from 8 to all 28 standard Nuke blend and Porter-Duff operations (`over`, `under`, `plus`, `from`, `minus`, `multiply`, `screen`, `divide`, `max`, `min`, `stencil`, `mask`, `in`, `out`, `atop`, `xor`, `copy`, `difference`, `exclusion`, `overlay`, `hard-light`, `soft-light`, `matte`, `disjoint-over`, `conjoint-over`, `average`, `geometric`, `hypot`) with matching CPU and `MERGE_WGSL` GPU implementations, `NaN`/`Inf`-safe zero-denominator guards, and full Properties dropdowns.
  - Wired `Merge2`'s `bbox` knob (`union`, `intersection`, `B`, `A`) preserving `B`'s format canvas and handling empty intersections safely, and added `invert_mask` (applied only when a mask is connected; conditionally serialized in TCL when `true`).
- **Spatial Filter Modes on `Transform` & `CornerPin2D` (`tanova-render/src/{ops.rs,lib.rs}`, `tanova-nodes/src/{transform.rs,corner_pin.rs}`, `tanova-ui/src/properties.rs`):**
  - Added `SampleFilter` (`impulse`, `bilinear` default, `cubic`, `mitchell`, `lanczos4`) with `tap_radius() + 1` gather margins, verified `+0.5` pixel-center alignment, alpha clamping, conditional TCL serialization (default `bilinear` omitted for backwards compatibility), and Properties filter dropdowns.
- **`tanova-cli` Colorspace & Channels Parity (`tanova-cli/src/main.rs`):**
  - `--out-exr` now honors target `Write` node `colorspace` and `channels` knobs automatically and supports an explicit `--colorspace <name>` override across all 6 spaces (`Linear`, `sRGB`, `Rec.709`, `Cineon`, `LogC3`, `ACEScg`) with desktop round-trip parity tests and updated `--help` text.
- **Tetrahedral 3D `.cube` LUT Interpolation (`tanova-render/src/color.rs`):**
  - Added Sakamoto 6-tetrahedra interpolation (`LutInterpolation::Tetrahedral`) for 3D `.cube` LUTs, preserving nonlinear neutral ramps accurately.
- **Interactive `BackdropNode` Corner & Edge Resizing (`tanova-ui/src/canvas.rs`):**
  - Added screen-sized bottom-right corner, right-edge, and bottom-edge resize handles (usable down to 25% zoom) with matching OS resize cursors, 60 FPS live local preview, enclosed-node click priority, and single-step atomic Undo.
- **HDR Numerical Safety Suite & Roadmap (`tanova-nodes/tests/hdr_safety.rs`, `ROADMAP.md`):**
  - Added workspace HDR stress tests verifying finite zero-`NaN`/zero-`Inf` outputs across cartridges, all 28 `Merge2` ops, all 5 spatial filters, and extreme-gamma `Grade`.
  - Recorded Phase 12 (`v0.8.0`) Milestones 37–40 in `ROADMAP.md`.
- **Worker-Thread Panic Airbag (`tanova-render/src/{pool.rs,tile.rs}`):** Wrapped sequential and multi-threaded `parallel_map_ordered` workers and scoped display-conversion workers in `std::panic::catch_unwind`, converting worker panics cleanly into `NodeError::Panic` instead of aborting the render or kernel thread.
- **Multi-Threaded Render CI Gate (`.github/workflows/ci.yml`, `tanova-render/src/shader.rs`):** Added a 4-thread concurrent `GpuComputeEngine` stress test and a dedicated `cargo test -p tanova-render -- --test-threads=4` step in GitHub Actions CI alongside the serial workspace gate.
- **Multi-Layer EXR AOV Import & Stress Suite (`tanova-io/src/{exr.rs,disk.rs}`):** Extended `load_exr` to import `Z`/`depth.Z` into `Channel::DepthZ` and non-beauty flat channels into `Channel::Custom(name)` with `TileBuffer::from_vec_or_uniform` collapse, Y-inversion, and data-window clipping; added corrupt/empty/truncated EXR tests, `DiskCache` corrupt-file worker recovery tests, and a 4K (`3840×2160`) multi-layer EXR stress test under `MemoryGovernor` caps.
- **Full 32-Node `.tnv`/`.nk` Round-Trip Suite (`tanova-parse/tests/round_trip_all_nodes.rs`):** Added end-to-end export-and-reload parity tests covering all 32 artist-facing nodes with non-default knobs, wired `Viewer`/`Dot`/`BackdropNode`/`disabled` topology, and multi-channel + broken-tangent animation curves.
- **1080p Benchmark Baseline-Delta Reporting & `Merge2` Rows (`tanova-cli/src/main.rs`):** Added `v0.7.5` reference timings and signed `delta %` columns to `--bench-1080p`, plus 2-branch `Merge2 (over)` benchmark rows at `1:1` (`40.5 ms`) and `1:2` Proxy (`8.6 ms`) with unit test coverage.
- **Multi-Tile Performance Parity & Zero-Copy AOV Test Suite (`tanova-nodes/tests/perf_parity.rs`):** Added `320×300` 4-tile regression tests guarding pixel accuracy, impulse symmetry, `Arc::ptr_eq` AOV preservation (`DepthZ`, `Custom`), and zero leaked `MemoryGovernor` permits across `Blur`, `Glow`, `Defocus`, `CornerPin2D` (all 5 filters), `Grade`, `Merge2`, and `Colorspace`.
- **Roto Multi-Shape Spline Holes & Shutter Motion Blur (`tanova-render/src/roto.rs`, `tanova-nodes/src/roto.rs`, `tanova-ui/src/{overlay.rs,properties.rs}`):**
  - Added ordered `RotoShapeOp` (`Add` / `Subtract`) shapes with backward-compatible `v2` ASCII encoding (single-shape `Add` stays byte-identical `v1`), shutter-sampled motion blur (`motion_blur`, `shutter`, `shutter_samples`) averaging fractional subframes with zero overhead when disabled, synchronized Viewer/Properties shape picker (`<`/`>`, `+ Shape`, `+ Hole`, `Add / Hole`, `Del Shape`), and single-gesture vertex/tangent drag Undo.
- **Viewer Linear + Display Pixel Sampler HUD & `Overlays` Menu (`tanova-render/src/{tile.rs,lib.rs}`, `tanova-ui/src/viewer.rs`):**
  - Added shared `apply_viewer_display_rgb` and `rec709_luma` helpers, upgraded the Viewer cursor HUD to a two-line scene-linear + display-transformed RGB + Rec.709 luma readout with a live color swatch, and added a compact `Overlays` toolbar menu toggling `Show BBox`, `Show ROI` (dashed cyan-teal ROI overlay mapped cleanly from proxy coordinates), and `Show Pixel HUD`.
- **Expanded Nuke Shortcuts (`tanova-ui/src/{canvas.rs,viewer.rs}`, `tanova-app/src/main.rs`):**
  - Added `Ctrl+A` (select all nodes), `Ctrl+X` (atomic cut with single-step Undo), Viewer hover `F` (fit image without moving the Node Graph), `Space` (timeline Play/Pause), and `Left` / `Right` (single-frame step).
- **ChromaKey Calibration Suite & Golden `.nk` Pixel-Diff Regression Suite (`tanova-render/src/chroma_key_raster.rs`, `tanova-nodes/src/chroma_key.rs`, `tanova-parse/tests/nk_golden_pixel_diff.rs`):**
  - Added 5 ChromaKey plate calibration and AOV `Arc::ptr_eq` tests (monotonic green/blue/red ramps, `screen_gain`/`screen_balance`/`clip_black`/`clip_white`, neutral-grey & skin-tone despill preservation, `Status`/`Alpha`/`Despilled` views, saturated HDR foregrounds) and 6 golden `.nk` end-to-end pixel-diff tests (`<= 1e-3` golden tolerance, `<= 1e-5` export-reload parity across premult/Merge2, spatial filters, LogC3/ACEScg, ChromaKey + Roto garbage matte, temporal/Bezier curves, and `v2` Roto holes + motion blur).

- **Curve Editor reference curves.** The plot shows all other animated curves on the selected node as semi-transparent references. Click a reference curve to activate its keys and tangent handles.
- **Backdrop expansion on paste and duplicate.** The smallest enclosing `BackdropNode` expands with standard padding when needed. One Undo restores the pasted nodes and the previous backdrop bounds.

### Changed

- **Zoomed-Out Node Card Clipping & Readability LOD (`tanova-ui/src/canvas.rs`):**
  - Clipped all interior node titles, `#id`, timing readouts, `VIEWER 1`/`2` pills, and `BackdropNode` header labels strictly to their box interiors, scaled title typography smoothly with zoom, and hid secondary labels at low zoom while keeping colored silhouettes, port pins, and active Viewer rings clear.
- **Premultiplied Viewer Texture Upload (`tanova-ui/src/viewer.rs`):**
  - Switched `ViewerPanel` `egui::ColorImage` upload from `from_rgba_unmultiplied` to `from_rgba_premultiplied` so zero-alpha non-black RGB outputs (`difference`, `minus`, `from`, additive glows) display visibly over the checkerboard and semi-transparent edges avoid double-premultiplication darkening.
- **Documentation Sync (`README.md`, `V1_BUCKET.md`, `CHANGELOG.md`):**
  - Removed stale `deny.toml` / `cargo-deny` pending notices (already configured and running in `.github/workflows/ci.yml`).
- **Serialized `GpuComputeEngine` & Shared Test Engine (`tanova-render/src/{shader.rs,ops.rs}`):** Serialized `wgpu::Device`/queue dispatch and readback behind an internal `Mutex` and shared one `OnceLock` test GPU engine across `tanova-render` tests, eliminating the intermittent Linux parallel `tanova-render` test segfault (verified 5/5 consecutive 4-thread runs).
- **Zero Production Unwraps/Panics Across All 8 Crates (`tanova-render`, `tanova-parse`, `tanova-nodes`):** Removed every remaining non-test `.unwrap()`, `.expect()`, `panic!()`, `unreachable!()`, and `todo!()` call across all eight workspace crates (`0` remaining in production source code).
- **Zero-Alloc Tile-Parallel `Blur` & 3-Stage Direct-Slice `Glow` (`tanova-render/src/ops.rs`, `tanova-nodes/src/{blur.rs,glow.rs}`):** Replaced per-tile nested row-thread barriers, 536 per-tile row `Vec` allocations, and 4 KiB strided Pass-2 reads with a contiguous cache-friendly separable Gaussian kernel (`blur_padded_rgba_serial`), tile-parallel `Blur` with pre-gather uniform skips, and 3-stage tile-parallel direct-slice `Glow` — cutting 1080p `Blur (size=12)` from `366.3 ms → 62.0 ms` (`-83.1%`, `13.2 ms` @ `1:2` Proxy) and `Glow (size=12)` from `818.4 ms → 146.5 ms` (`-82.1%`, `32.8 ms` @ `1:2` Proxy).
- **Faster `CornerPin2D` Warp & Stack Filter Taps (`tanova-render/src/ops.rs`):** Resolved edge/tile geometry once per tap across all 4 RGBA channels instead of 4× per tap, replaced per-pixel heap `Vec` allocations on `Cubic`/`Mitchell`/`Lanczos4` with stack arrays, and skipped dense output allocations on uniform/transparent tiles — cutting 1080p `CornerPin2D` from `177.3 ms → 109.6 ms` (`-38.2%`, `37.9 ms` @ `1:2` Proxy).
- **Zero-Clone AOV Pass-Through (`tanova-render/src/{ops.rs,color.rs}`):** Replaced clone-and-retain on `merge_raster`, `grade_raster`, and `color.rs::transform_raster` with fresh `Raster2D::new(...)` plus non-RGBA AOV `Arc` cloning only, eliminating wasted RGBA `HashMap` clones and `Arc` refcount churn per frame.
- **Reusable Single-Submit GPU Scratch Buffers (`tanova-render/src/shader.rs`):** Replaced per-tile `wgpu::Buffer` allocations and multi-submit readbacks with grow-only reusable `GpuScratchBuffers` inside `EngineInner`'s serialized lock, encoding compute passes and staging copy in one `CommandEncoder` / `queue.submit`.
- **Zero-Double-Copy Viewer Display Conversion (`tanova-render/src/{tile.rs,lib.rs}`, `tanova-ui/src/viewer.rs`):** Added `Raster2D::write_top_left_rgba8_with_view_into` and reused Viewer scratch storage to eliminate the redundant `7.91 MiB` intermediate `1080p` buffer allocation on every scrubbed frame.
- **Shortcut Scope & Modifier Isolation (`tanova-ui/src/{canvas.rs,overlay.rs,curve_editor.rs}`, `tanova-app/src/main.rs`):** Tightened modifier, hover, panel-focus, and modal guards across Canvas (`Delete`/`Backspace`, `Tab`), Roto (`Z`/`Shift+Z`/`Enter`/`Delete`), Curve Editor, and App file shortcuts so panels never steal keys from each other or text widgets.

- **Wall-clock playback pacing.** Playback follows `timeline.fps` (24 fps by default). Catch-up is capped at two frames per tick, and pausing, scrubbing, or stepping resets the playback clock immediately.

### Fixed

- **Separable `Merge2` Premultiplied Alpha Compositing (`tanova-render/src/{ops.rs,shader.rs}`):**
  - Fixed `overlay`, `hard-light`, and `soft-light` blacking out background pixels where foreground `A` is transparent (`A.a == 0`) by applying exact premultiplied W3C/Nuke alpha compositing identically across CPU and `MERGE_WGSL`.
- **HDR Extreme-Gamma Overflow (`tanova-nodes/src/color_correct.rs`, `tanova-render/src/{ops.rs,shader.rs}`):**
  - Fixed low-gamma bright-HDR overflow to `Inf`/`NaN` in `ColorCorrect` and `Grade` (both CPU and `GRADE_WGSL`) via pre-overflow gamma ceilings.
- **Spatial Resampler Accuracy (`tanova-render/src/{ops.rs,shader.rs}`, `tanova-nodes/src/corner_pin.rs`):**
  - Fixed `Impulse` filter selecting the lower tap instead of the nearest pixel center, and added missing bilinear alpha clamping across affine CPU/GPU and perspective CPU paths.
- **`Merge2` `union`/`intersection` Bounds (`tanova-nodes/src/merge.rs`):**
  - Fixed `union` and `intersection` bbox modes to derive from the background's data window while preserving its format.
- **Deterministic Viewer ROI Test (`tanova-ui/src/viewer.rs`):**
  - Hardened `viewer_sends_tile_aligned_roi_only_until_fit` against environment-dependent viewport/font layout differences.
- **Layered `rgba.*` EXR Channel Deduplication (`tanova-io/src/exr.rs`):** Fixed layered `rgba.*` beauty channels being imported a second time as `Channel::Custom(...)` and tightened exact channel-name matching so channels like `motion.Y` never collide with luma `Y`.
- **Outgoing-Only Broken Tangent Serialization (`tanova-kernel/src/types.rs`):** Fixed outgoing-only broken keyframes acquiring an unintended explicit incoming slope during `.tnv`/`.nk` export.
- **`Blur` 4× Buffer Over-Reservation (`tanova-nodes/src/blur.rs`):** Fixed packed RGBA `[f32; 4]` apron vector over-reserving `padded_len * 4` elements instead of `padded_len`.
- **`CornerPin2D` Tile-Grid Ordering (`tanova-render/src/ops.rs`):** Fixed tile-grid indexing order during multi-tile parallel perspective warps.
- **Braced Text-Knob Parsing in `.nk` Loader (`tanova-parse/src/nk_stack.rs`):** Fixed the `.nk` parser treating braced string knob payloads such as `v2` `roto_data` as numeric lists instead of preserving text for declared string knobs.

- **Save As media paths.** Moving an existing project to a new folder rebases relative `Read`, `Write`, and `CubeLUT` paths while preserving sequence tokens such as `%04d` and `####`.
- **External CubeLUT edits.** The DAG cache key includes LUT file length and modification time so a modified `.cube` reloads on the next pull of the same frame without a manual `Purge`.
- **OpenEXR sequence resume.** `skip_existing` checks the header, chunk offsets, and final compressed chunk before skipping a frame. Empty, corrupt, or truncated frames are re-rendered.

### Known issues and limitations

- Higher-order spatial filters (`impulse`, `cubic`, `mitchell`, `lanczos4`) on `Transform` and `CornerPin2D` currently evaluate on CPU (only `bilinear` runs on `TRANSFORM_WGSL`) to guarantee exact numerical parity.
- `Merge2` merges RGBA channels only; non-RGBA AOV planes pass through from `B` via zero-copy `Arc` clone (`also_merge` / multi-layer routing is not yet implemented).
- `Defocus (8.0)` currently runs on CPU (`~39 ms` at `1:2` Proxy on 1080p); GPU acceleration is deferred past `v0.8.0`.
- Roto `[+Key Shape]` vertex keyframes are stored inside `roto_data` and are edited in the Viewer/Properties rather than displayed as numeric F-curves in the Curve Editor (numeric knob `K` curves load and edit normally in the Curve Editor).
- `tanova-nodes/tests/perf_parity.rs` takes ~13 s in unoptimized debug builds due to 5-filter multi-tile `CornerPin2D` sweeps (fast in release).
- Unsaved (`Untitled.tnv`) projects store absolute media paths. Media more than two parent directories above the project or on another Windows drive remains absolute.
- Windows `.exe` installers and binaries are unsigned. SmartScreen may show an unknown-publisher warning on first launch.
- Curve Editor tangent handles use slope-driven Hermite interpolation. Horizontal handle length cannot be edited independently.
- External OpenColorIO (`.ocio`) config loading is pending. Built-in pure-Rust `ColorSpace` and `.cube` LUTs provide the color pipeline.
- Clicking `Fit` after editing `Blur` or `Defocus` at tight zoom on a 1920×1080 frame at `1:1` re-evaluates previously ROI-skipped tiles (about 0.5–0.8 s on the reference machine). `1:2` Proxy cuts this by about 5×.
- `PlaybackRamCache` enforces a 128-frame cap and evicts to maintain 70% `MemoryGovernor` headroom. It has no exact per-entry byte budget.
- Viewport ROI tile culling covers `Blur`, `Defocus`, `Glow`, and `CheckerBoard2`. Other generators and filters evaluate full-format tiles.
- Write cancellation is checked between frames. An in-flight EXR encode finishes its atomic temporary-file write and rename before the job exits.
- Free-space preflight uses platform disk-space queries and is best-effort. A filesystem can still fill between the preflight and the write.
- `Dag::pull` evaluates independent branches serially. Tile work can still run across multiple CPU cores.

## [0.7.5] - 2026-12-04

### Added

- **Byte-Aware GreedyDual-Size Mid-Graph `OpHash` Cache (`tanova-kernel`, `tanova-render`, `tanova-nodes`):**
  - Added `TileBuffer::dense_bytes()` and pointer-deduplicated `Raster2D::estimated_bytes()` (counting shared `Arc<TileBuffer>` instances once and uniform tiles as 0 bytes).
  - Added `Packet::estimated_bytes()`, `set_estimated_bytes()`, `with_estimated_bytes()`, and stamped raster estimates across all 26 raster-producing node cartridges via `util::raster_packet` / `util::stamp_raster_bytes`.
  - Upgraded `Dag` mid-graph `OpHash` caching to byte-aware GreedyDual-Size priority (`cost_us / size_kib`) with a `512 MiB` default byte cap (`DEFAULT_MAX_CACHE_BYTES`), oversized-packet bypass (prevents a single giant frame from flushing hot upstream entries), immediate shrink eviction on `set_max_cache_bytes`, and a `CacheMut` drop guard that keeps `cached_bytes` synchronized.

- **`v0.7.5` Release Packaging, App Identity & GitHub Actions Release Pipeline (`Cargo.toml`, `tanova-app`, `tanova-cli`, `assets/`, `packaging/`, `scripts/`, `.github/workflows/release.yml`):**
  - Bumped workspace version to `0.7.5` and added `--version` / `-V` support to both `tanova-app` and `tanova-cli`.
  - Added a pure-Rust `64x64` RGBA desktop window icon and `.tnv` startup file-argument loading to `tanova-app`, plus scalable/bitmap app icons (`tanova.svg`, `tanova-256.png`, `tanova.ico`).
  - Added Linux packaging (`scripts/package-linux.sh`, `AppRun`, `.desktop`, `tanova-mime.xml`, `install.sh`, `uninstall.sh`) producing portable `.tar.gz` and `.AppImage` bundles with `SHA256SUMS`.
  - Added Windows packaging (`scripts/package-windows.ps1`, `packaging/windows/tanova.iss`) producing an Inno Setup `.exe` installer (Start Menu/Desktop shortcuts, `.tnv` file association, uninstaller) and portable `.zip`.
  - Added `.github/workflows/release.yml` to build and verify Linux (`.AppImage`, `.tar.gz`) and Windows (`-setup.exe`, `.zip`) artifacts with combined `SHA256SUMS.txt` on `v*` tags and manual `workflow_dispatch` dry-runs.

- **Pure-Rust Color Pipeline & Adobe `.cube` 1D/3D LUT Engine (`tanova-render/src/color.rs`, `tanova-render/src/lib.rs`):**
  - `ColorSpace` (`Linear`, `sRGB`, `Rec.709`, `Cineon`, `LogC3`, `ACEScg`) with sign-preserving extended transfer functions, Kodak Cineon / ARRI LogC3 log curves, and Bradford-adapted ACEScg AP1 ↔ Linear sRGB 3×3 matrices.
  - Pure-Rust Adobe Cube 1.0 `.cube` parser (`CubeLut::parse`, `CubeLut::from_file`) supporting BOM/CRLF/comments, `TITLE`, custom `DOMAIN_MIN`/`DOMAIN_MAX`, 1D linear interpolation, and 3D red-fastest trilinear interpolation with strict validation.
  - Tile-based `colorspace_raster` and `cube_lut_raster` operators preserving alpha and non-RGBA AOV channels, supporting `mix` + optional mask blending, zero-permit uniform tile fast paths, and `TileBuffer::from_vec_or_uniform` collapse.

- **`Colorspace` & `CubeLUT` Node Cartridges (`tanova-nodes/src/{colorspace.rs,cube_lut.rs,lib.rs}`):**
  - Registered `Colorspace` (`in_space`, `out_space`, `mix`, optional mask) and `CubeLUT` (`file`, `mix`, optional mask, bounded process-local `(path, mtime, len)` parsed LUT cache, clean passthrough when `file` is empty) with lossless `.tnv`/`.nk` TCL serialization.
  - Exposed both nodes under the `Color` category in `+ Add Node` and `Tab` search (`tanova-ui/src/{canvas.rs,theme.rs}`).

- **Optional `colorspace` Tags on `Read` & `Write` (`tanova-nodes/src/{read.rs,write.rs}`):**
  - Added `colorspace` knob (defaulting to `Linear` with zero overhead and byte-identical legacy TCL serialization when `Linear`).
  - `Read` linearizes tagged EXR frames after `DiskCache` fetch and before proxy downsampling so switching colorspace updates immediately without stale cache.
  - `Write` remains a zero-copy passthrough in the interactive Viewer and encodes linear frames to the selected `colorspace` on disk export.

- **Properties Colorspace Dropdowns & `.cube` File Browser (`tanova-ui/src/properties.rs`, `tanova-app/src/main.rs`):**
  - Rendered `ColorSpace::ALL` dropdowns for `Colorspace`, `Read`, and `Write` in Properties with full per-knob and universal `Reset` support.
  - Added `FileModalState::BrowseCubeLut` (`Select Cube LUT (.cube)`) with case-insensitive `.cube` filtering and validation, project-relative path formatting, and undoable `SetKnob` updates.

- **Cubic Hermite Tangents & Lossless `.tnv`/`.nk` Slope Round-Trip (`tanova-kernel`, `tanova-parse`):**
  - Extended `Keyframe` with `in_slope: Option<f64>`, `out_slope: Option<f64>`, `broken: bool`, and `Keyframe::new`.
  - Added `auto_slope` (overshoot-free local extrema clamping with smooth interior flow), `effective_in_slope`, `effective_out_slope`, `set_key_slopes`, `flatten_key_tangents`, and `reset_key_tangents` on `AnimationCurve`, preserving existing tangents on `Smooth` value updates.
  - Upgraded `AnimationCurve::evaluate` to exact cubic Hermite interpolation (matching 2-key smoothstep for auto tangents) and updated `to_nuke_tcl` / `parse_nuke_curve` to serialize and parse unified (`s<val>`) and broken (`s<in> t<out>`) slope tokens losslessly while remaining byte-identical for legacy auto-tangent curves.

- **Curve Editor Depth UI (`tanova-ui/src/curve_editor.rs`, `tanova-kernel/src/bus.rs`, `tanova-app/src/main.rs`):**
  - Draggable aspect-safe Bezier tangent handles on selected keys with distinct visual cues for unified smooth vs. broken (`Alt`-drag or `B`) handles, plus screen-space angle capping during interactive drags while preserving full precision on stored/parsed slopes.
  - Multi-key marquee box selection (`Shift` to extend), explicit key insertion (double-click, `Ctrl+Click`, or `+ Key`), snapshot-driven batch key dragging preserving tangent state, and batch presets (`Fit (F)`, `Auto (Z)`, `Flat (H)`, `Linear (L)`, `Const (K)`, `Break / Unify (B)`, `Delete`/`Backspace`) cleanly scoped away from Viewer/Roto and modal inputs.
  - Coalesced non-undoable `KernelMessage::PreviewKnobCurve` for real-time Viewer updates during key/tangent drags, committing exactly one atomic `SetKnobCurve` Undo entry on pointer release regardless of drag duration.

- **Per-Knob & Universal Node `Reset` Controls (`tanova-ui/src/{properties.rs,modal_style.rs}`, `tanova-app/src/main.rs`):**
  - Added lazily cached `default_knobs_cache` on `TanovaApp`, epsilon-safe default comparison, pure-vector `paint_icon_reset`, inline per-knob Reset icons, and a universal `Reset` button beside `[Bypass (D)]` in the Properties header.
  - Both reset actions clear modified editable values and associated animation curves in a single atomic Undo command while preserving hidden/structural node state.

- **Studio Typography (`tanova-ui/src/fonts.rs`, `tanova-ui/assets/fonts/`):**
  - Embedded static `OFL-1.1` **IBM Plex Sans** (Regular, SemiBold) and **IBM Plex Mono** (Regular) fonts, installed once per `egui::Context` via a sentinel flag so there are zero per-frame font-atlas rebuilds.

- **Theme-Matched Pro-Tool Modal System (`tanova-ui/src/modal_style.rs`):**
  - Unified modal shell adapting dynamically to `Classic`, `Slate`, and `Midnight` themes, with theme-accent primary CTAs, translucent selection highlights, pure `egui::Painter` vector icons (zero Unicode `▯` tofu boxes), and full-width headers/dividers/footers.

- **Redesigned All Five Popup Surfaces (`render_dialog.rs`, `canvas.rs`, `tanova-app/src/main.rs`):**
  - Two-pane `Add Node` (`Tab`) browser with left category rail (`All`, `I/O`, `Color`, `Filter`, `Transform`, `Keyer`, `Utility`), recessed search bar, and custom-painted rows with vector glyphs.
  - Aligned `Render Sequence` (`480 px`) and `Render Cancelled`/`Complete` (`450 px`) dialogs with `Range`/`Scale` dropdowns and clean single-line telemetry.
  - Two-pane `640 px` File Browser (`Open Project`, `Save Project`, `Select Read/Write EXR`) with `Location:` bar, `Places`/`Recent` sidebar, and 3-column `Name | Type | Size` table.
  - Compact `430 px` `Save Changes` and `Crash Recovery` alerts with painted document icon, left-aligned destructive actions, and right-aligned primary confirmations.

- **Bounded Viewer Playback RAM Cache & Green Timeline Bar (`tanova-kernel`, `tanova-ui`, `tanova-app`):**
  - `PlaybackRamCache` owned by `kernel_loop` (`max_frames = 128`, O(1) lookup keyed by `(viewer_node, frame_i64, graph_generation)`, LRU eviction enforcing 70% `MemoryGovernor` headroom, fractional `SetTime` bypass, and skipping the 2-16 ms post-render yield on RAM hits).
  - Automatic cache invalidation on graph mutations, `Undo`/`Redo`, `SetProxyScale`, `SetProjectDir`, `SetViewportRoi`, `PurgeCache`, `NewScript`, `ReplaceDag`, and `ActiveWriteJob::start`.
  - `KernelEvent::PlaybackCacheUpdated(Vec<i64>)` and a `2.5 px` emerald-green cached-frame bar painted along the top edge of the Viewer timeline rail merging contiguous cached frame spans.

- **Top-Down `ViewportRoi` & `ClipOutputToFormat` ROI Culling (`tanova-kernel`, `tanova-render`, `tanova-nodes`, `tanova-ui`):**
  - Kernel-agnostic `ViewportRoi` and `ClipOutputToFormat` context markers in `tanova-kernel/src/types.rs` with `OpHash` differentiation only when present (byte-identical hashes when unset).
  - Tile-quantized (`256 px` outward) zoomed Viewer ROI dispatch (`KernelMessage::SetViewportRoi`) with automatic stale-ROI clearing on proxy/viewer/script switches and strict full-frame uncropped export locking inside `ActiveWriteJob`.
  - `RegionOfInterest` helpers (`new`, `pad`, `intersect`) and `tile_coords_for_roi` in `tanova-render/src/coords.rs`.
  - End-to-end ROI clipping and radius-padded `upstream_inputs` aprons across `Blur`, `Defocus`, `Glow`, and `CheckerBoard2`, while `Transform`, `CornerPin2D`, `Reformat`, and `Mirror` strip upstream ROI/clip markers so spatial warps stay uncropped.

- **Uniform Tile Collapse & Border-Tile Spill Elimination (`tanova-render`, `tanova-nodes`, `tanova-cli`):**
  - `TileBuffer::from_vec_or_uniform` and `TileBuffer::collapse_if_uniform` collapsing all-constant dense tiles back to 4-byte `Uniform` storage and immediately releasing their `MemoryPermit`.
  - `defocus_raster_with_roi` and `ClipOutputToFormat` cutting `256x256` `Defocus(4.0)` Viewer allocations from 9 tiles (`9.75 MiB`) down to 1 tile (`1.00-1.75 MiB`, an 89.7% reduction), plus matching regression tests and `--bench-1080p` rows.

- **Interactive `Render Sequence` Dialog Controls (`tanova-ui`, `tanova-app`):**
  - Directly editable `Node:` (`WriteNodeOption` switcher), `Output:` (`TextEdit` with plain `Ctrl+V` paste, safe `Enter` focus release, and seamless `BrowseWriteExr` folder-picker round-trip), and `Channels:` (`rgba` / `all`) controls that dispatch `SetKnob` before export only when values actually changed.

- **Project-Relative Media Paths (`tanova-io`, `tanova-kernel`, `tanova-nodes`, `tanova-cli`, `tanova-app`):**
  - Pure-`std` lexical path helpers in `tanova-io/src/path.rs`: `normalize_lexical_path`, `resolve_project_path`, `try_make_project_relative` (with 2-parent-hop cap and cross-drive/root guard), and `format_portable_path`.
  - `ProjectDir` on `EvalContext` (`tanova-kernel`) with `OpHash` differentiation when `Some`, `KernelMessage::SetProjectDir` cache invalidation, and automatic directory sync on `NewScript`, `Open`, `SaveScript`, and `Restore Session`.
  - Additive `ContextFrameExporter` and `ContextFramePathResolver` callbacks (with legacy fallback) so `Write` exports and `skip_existing` resume resolve relative paths in `ActiveWriteJob`.
  - Project-relative path resolution in `ReadNode`, `Write` (`resolve_write_output_path_in_context` / `export_packet_with_write_knobs_in_context`), and `tanova-cli --script`, plus the `"Store relative to project"` toggle in the EXR browser (opening relative knobs directly in their resolved directory).

- **Recent Projects (`tanova-io/src/recent.rs`, `tanova-app`):**
  - Atomic pure-`std` `RecentProjects` store (`MAX_RECENT_PROJECTS = 10`, same-directory temp file + `sync_all` + `rename`, `default_recent_projects_path`, isolated to `None` in `--check-headless` and unit tests).
  - `File -> Open Recent` submenu with full-path hover tooltips, `Clear Recent`, automatic self-healing removal of missing files with an error notice, and `PendingUnsavedAction::OpenRecent` unsaved-changes guard (never recording `autosave.tnv`).

- **File Browser Navigation & Filtering (`tanova-app`):**
  - `"Show all files"` checkbox in the file browser displaying non-project/EXR files with pure-ASCII `[FILE]` prefixes.
  - Editable `Path:` address bar with `Go`/`Enter` navigation (`~` expansion, relative resolution, file/parent jumping), one-click quick-jump buttons (`[Home]`, `[/tmp]`, `[Project]`), and `+ Create Folder` directly inside `Save As`.

- **Smart Duplicate & Paste Placement (`tanova-ui/src/canvas.rs`, `tanova-app`):**
  - Collision-aware `compute_smart_paste_offset` (ignoring `BackdropNode` obstacles) placing repeated `Ctrl+D` duplicates side-by-side without overlaps and centering `Ctrl+V` pastes at the canvas cursor when hovering over empty space.

### Changed

- Bumped workspace and crate version to `0.7.5`.
- Updated GitHub Actions `ci.yml` and `release.yml` to run workspace tests deterministically with `RUST_TEST_THREADS=1` and `--no-fail-fast` for full multi-crate visibility on Linux and Windows.
- Moved `pollster` to `[dev-dependencies]` in `tanova-render/Cargo.toml` and scoped Linux-only `/proc/meminfo` constants in `tanova-kernel/src/governor.rs` under `#[cfg(target_os = "linux")]` for zero-warning Windows builds.
- **Modal shell:** Replaced stock `egui::Modal`/`egui::Window` chrome with the restrained achromatic pro-tool system; removed all literal `[Square Brackets]` from visual button labels; `draw_tab_search` keeps `Area::fixed_pos` geometry so the existing Tab-click test passes untouched.

### Fixed

- **Windows path & file persistence fixes (`tanova-io`, `tanova-app`, `tanova-kernel`, `tanova-nodes`):**
  - Preserved native Windows drive (`C:\...`) and UNC (`\\server\share\...`) roots in `format_portable_path` so saved recent-project paths never lose their root separator.
  - Fixed `try_make_project_relative` to handle Windows drive prefixes cleanly with case-insensitive drive-letter matching and return `None` across different drives; removed the `#[cfg(windows)]` blind spot in `component_eq` using `PrefixComponent::as_os_str()`.
  - Removed `.escape_default()` from `"Recent project not found"` status messages so Windows paths display with single backslashes instead of doubled backslashes.
  - Added Windows-safe pre-rename destination cleanup (`remove_file` on the success path before `std::fs::rename`) in project saves, autosaves, EXR atomic writes, and recent-projects persistence.
  - Updated `tanova-nodes` read-cache unit tests to use platform-correct drive-rooted virtual paths on Windows.
- **CI reliability:** Replaced a fixed 50 ms sleep in `autosave_schedules_wakeup_fires_after_idle_and_stops_spinning` with a frame-pumping poll loop so async kernel autosaves pass deterministically on contended CI runners.
- **Properties Panel Minimum-Width Snap-Back (`tanova-app/src/main.rs`, `tanova-ui/src/properties.rs`):** Enabled shrinking the right Properties panel cleanly down to `220 px` even when wide RGBA nodes (e.g., `Grade`) are selected by keeping the header compact and scrolling wide knob rows horizontally.
- **Curve Editor Toolbar Overlap & Clipped Axis Labels (`tanova-ui/src/curve_editor.rs`):** Moved keyframe telemetry onto a dedicated non-selectable status strip so readout text never collides with toolbar buttons or hijacks the cursor, reserved clean axis label gutters, clipped curve/handle painting to the inner plot rect, and aligned zoom/coordinate minimum spans (`1.0` frame / `0.01` value) to eliminate pointer drift at tight zoom.
- **`Transform` & `Merge2` High-Resolution Cropping (`tanova-nodes/src/{transform.rs,merge.rs}`):** Fixed `Transform` (including concatenated transform chains at `1:1` and `1:2` Proxy) and `Merge2` using `ctx.project_format()` (`256x256`) instead of upstream input formats, eliminating the bottom-left `256x256` crop on `1920x1080` plates.
- **`Render Sequence` `Range: Current` Reset (`tanova-ui/src/render_dialog.rs`):** Added explicit `RenderRangePreset` (`Write`, `Timeline`, `Current`, `Custom`) tracking so selecting `Current` remains on `Current` even when `Write`'s default range is also `1..=1`, switching to `Custom` only on manual `First`/`Last` edits.
- **`Defocus` Empty-Active Border Allocation (`tanova-render/src/ops.rs`):** Fixed `compute_defocus_tile` allocating a 1 MiB dense zero vector when `active.is_empty()`, returning `DefocusTileResult::Uniform([0.0; 4])` instead.
- **Linux Plain `Ctrl+V` Clipboard Paste (`tanova-app/src/main.rs`):** Disabled `eframe`'s native Linux clipboard shortcut translation (which silently swallowed plain `Ctrl+V` when `egui-winit`'s `clipboard` feature was disabled and its app-local buffer was empty) and handled fresh OS clipboard paste via `arboard` in `raw_input_hook`, fixing plain `Ctrl+V` across `Path:`, `New Folder:`, `File:`, and Properties inputs without double-pasting or breaking canvas `Ctrl+C`/`Ctrl+V`.
- **Disappearing `New Folder:` Text & Modal `Enter` Scoping (`tanova-app/src/main.rs`):** Persisted `file_browser_new_folder` across frames in `Save As` (replacing a per-frame temporary `String::new()`) and scoped `Enter` strictly to the active input (`Path:` navigates, `New Folder:` creates folder, `File:` confirms).
- **Readable Inline Error Banner (`tanova-app/src/main.rs`):** Replaced the generic `"Script error"` dock label with the actual sanitized pure-ASCII error message (full text on hover) and a clickable `[x]` dismiss button.

### Known issues and limitations

- Running `cargo test --workspace` with default parallel threads on Linux can occasionally hit a `tanova-render` test-process segfault; running with `RUST_TEST_THREADS=1` passes all 514 tests deterministically.
- Windows `.exe` installer and binaries are currently unsigned, so Windows SmartScreen may show an unknown-publisher warning on first launch.
- `cargo-deny` (`deny.toml`) automated license auditing is still pending.
- Unsaved (`Untitled.tnv`) projects keep absolute media paths until saved; media located more than 2 parent directories above the `.tnv` file (or on a different Windows drive letter) intentionally remains absolute.
- Using `Save As` to move a `.tnv` into a different directory updates `ProjectDir` for subsequent evaluation, but does not automatically rewrite existing relative path strings already stored inside `Read`/`Write` knobs.
- Smart duplicate/paste avoids overlapping non-`BackdropNode` cards, but does not automatically resize an enclosing `BackdropNode` to fit newly duplicated nodes inside it.
- Curve Editor currently edits one channel at a time from the left channel list rather than overlaying multiple curves simultaneously in the same plot.
- Tangent handle weight (horizontal Bezier handle length) is currently slope-driven (Hermite) rather than weighted cubic Bezier control points.
- Optional external OpenColorIO (`.ocio`) config loading is not yet implemented (tracked separately in `V1_BUCKET.md`).
- `tanova-cli --out-exr` writes the evaluated target raster directly and does not apply a `Write` node's `colorspace` tag; use `Write` export or a `Colorspace` node for encoded CLI output.
- Updating an external `.cube` file on disk is detected automatically on the next node evaluation; an already-cached Viewer frame may require a refresh or `Purge` to re-evaluate.
- Clicking `Fit` after modifying `Blur`/`Defocus` while tightly zoomed into a `1920x1080` frame at `1:1` incurs a brief CPU recompute (~0.5-0.8 s) to evaluate the previously skipped off-screen tiles (`1:2` Proxy via `Ctrl+P` cuts this by ~5x).
- Viewer playback currently advances by 1 frame per UI draw tick rather than a wall-clock target-FPS pacing accumulator (e.g., 24/30 fps).
- `PlaybackRamCache` enforces a 128-frame cap plus 70% `MemoryGovernor` headroom eviction rather than exact per-entry byte-budget accounting (tracked under upcoming byte-aware cache hardening).
- ROI tile culling is currently implemented on `Blur`, `Defocus`, `Glow`, and `CheckerBoard2`; other generators/filters still evaluate full format tiles.

## [0.7.0] - 2026-11-29

**Phase 9 — Masking, Keying & Error UX (Milestone 28).**

### Added

- **Shared Viewer overlay module (`tanova-ui/src/overlay.rs`):** every 2D handle (`Transform` jack, `CornerPin2D` corners, `Ramp` endpoints) lives in one input path that runs strictly before pan/drag handling. `OverlayViewport` reproduces the Viewer coordinate helpers proxy-safely so all handles write full-resolution logical coordinates even at 1:2/1:4 proxy.
- **`OverlayState` / `OverlayResponse`:** `is_dragging()`, `consumed_pointer`, and `commands` shared across overlay kinds.
- **`emit_2d_knob_command`:** preserves untouched channels (`[x, y, prev[2], prev[3]]`) and auto-keys via `Batch([SetKnob, SetKnobCurve])` when the knob has an active curve.
- **`Ramp` Viewer handles:** `p0`/`p1` read from effective `KnobValue::Color`, `Color32::from_rgb(100,200,255)` 1.5 px guide line, 7.0 px `"P0"`/`"P1"` handles highlighted on hover/drag, full-resolution logical coords, pan suppressed, `request_repaint`.
- **`ViewerPanel`:** `show` signature and `is_dragging_overlay()` remain 100% backward-compatible; the overlay refactor keeps `Transform` (red X/green Y/crosshair/dashed box/smooth drag) and `CornerPin2D` (orange quad + numbered handles clamped to `[-fw..=2*fw, -fh..=2*fh]`, auto-key) behavior identical.

### Changed

- **Node Error Badges & Viewer banner:** `NodeErrorInfo { node, message, crashed }` and `KernelEvent::NodeErrors(Vec<NodeErrorInfo>)` emitted on every `render_viewer()` pass (empty vec clears), reporting the exact failing origin node (e.g. `Read #4` → `NodeId(4)`, never the Viewer `NodeId(3)`).
- **`GraphMirror::node_errors`:** updated on `NodeErrors`, pruned on `RemoveNode`, cleared on `clear()`/`NewScript`/`ReplaceDag`.
- **Canvas:** 2.0 px `Color32::from_rgb(235,75,70)` border plus `"CRASH"`/`"ERR"` pill on erroring nodes; the `Order::Tooltip` hover area shows the truncated error reason even without timing data.
- **`ViewerPanel::active_error`:** non-blocking dark-red banner (`Color32::from_rgba_unmultiplied(120,24,24,225)`, 1 px bright-red border, one truncated line, full text on hover) pinned to the top interior edge of the Viewer viewport.

### Fixed

- **`Blur` now filters alpha:** `BlurParams` carries `blur_alpha` (`u32` for 16-byte WGSL alignment), and `Blur` convolves all four premultiplied RGBA channels so antialiased cutouts stay halo-free; `Glow` sets it to `0` and keeps RGB-only bloom with untouched base alpha.
- **`Glow` zero-highlight `effect_only`:** no longer emits an all-zero RGBA tile before reading the mask input; it routes through the mask-aware composite with `bloom = [0,0,0]`, so mask `0` returns the input, mask `0.5` blends halfway toward black, and base alpha survives.
- **Grade-family unpremult policy:** `Grade`, `ColorCorrect` and `Saturation` use exact `effective_mix <= 0`/`>= 1` endpoints, a consistent `unpremult -> process -> premult` order, and force processed RGB to `[0,0,0]` at `alpha == 0` or non-finite alpha so `offset`/`lift`/`gain` can never leak RGB onto transparent pixels. `Saturation` no longer produces `inf`/`NaN` from `rgb / tiny_alpha`.
- **`Merge2` Multiply:** two super-blacks stay negative per component (`if a < 0.0 && b < 0.0 { a } else { a * b }`) on both CPU and WGSL, with exact mix `0`/`1` endpoints.
- **`Unpremult` tiny alpha:** removed the `|alpha| <= 1e-5` passthrough; only `alpha == 0` or non-finite alpha is a passthrough, and tiny signed factors (`±1e-6`) round-trip cleanly with `Premult`.
- **Missing-alpha consistency:** an absent `RgbaAlpha` plane is implicit `1.0` inside `raster.bbox` and `0.0` outside in `BlackOutside` (uniform, gathered, warped, defocused, premult and blur paths, plus the fast display converter); a present-but-sparse alpha tile stays `0.0`.
- **Resampler boundary taps:** `Transform`, `Reformat`, `CornerPin2D` and downsampling resolve each bilinear tap independently against the bbox/edge mode, so the outer `[-0.5..0.5]` half-pixel strip blends toward transparent black instead of being rejected or hard-clamped.
- **Mask uniformity:** `uniform_mask_value` checks an empty region / empty bbox intersection (`Some(0.0)`) and a region crossing the bbox boundary (`None`) before the `Some(1.0)` fallback, matching `mask_value`.
- **Viewer error banner text:** drawn at `banner_rect.left() + 10.0` with `Align2::LEFT_CENTER`, vertically centered against the banner.

**Phase 9 — Extensible Shape Data Model & Interactive `Roto` (Milestone 29).**

### Added

- **`tanova-render/src/roto.rs`:** `RotoPoint`, `RotoKeyframe`, `RotoShape`, `RotoDocument` — an extensible Bezier shape data model with keyframe evaluation (smoothstep interpolation, clamp at edges, safe handling of differing point counts), `set_key`/`remove_key`/`has_key_at`/`keyframe_times`/`edit_points` methods, and zero-whitespace pure-ASCII TCL-safe serialization (`encode`/`decode`) with no `{`/`}`/`"`/newlines. Shapes default to `animated = false` (static; no timeline ticks) until explicitly keyed via `[+Key Shape]` or `SetKnobCurve`; static shapes edit `keyframes[0]` in place without becoming animated.
- **`rasterize_roto_matte`:** fast antialiased scanline rasterizer with 4x supersampled even-odd coverage, cubic Bezier flattening (bounded 20-segment subdivision), optional 2-pass separable Gaussian feathering, exterior-tile uniform fast path (zero governor bytes), and uniform-tile collapse.
- **`Roto` cartridge (`tanova-nodes/src/roto.rs`):** 1 optional input (`PortId(0)`), knobs `roto_data`/`output`/`feather`/`opacity`/`invert`/`format_width`/`format_height`. Wired: composites the matte onto upstream RGB (or alpha). Standalone: generates its own format (honoring explicit knobs or the project format), sharing matte tiles across R/G/B/A for premultiplied white mattes.
- **Interactive Viewer Bezier tool:** `Roto` overlay paints the spline, vertex handles (5.5px) and tangent arms/handles; hit-tests tangents then vertices; clicks vertex 0 to close an open shape, clicks empty space to add a point, drags to reshape in full-resolution logical units, `Enter` closes, `Backspace`/`Delete` removes a vertex without deleting the node, auto-keys at the playhead frame when animated.
- **`Roto` properties:** `roto_data` hidden from the text loop; `output` as `rgba`/`alpha` ComboBox, `opacity` slider, `feather` DragValue; Shape Controls bar with `[Close/Open Shape]`, `[+Key/Del Shape Key]`, `[Clear Shape]`.
- **Canvas:** `Roto` added to `CONTEXT_MENU_KINDS`/spawnable kinds and the single-key **`O`** shortcut (Nuke muscle memory), bottom pill hint updated.
- **Timeline:** Roto shape keyframes (`roto_data` keyframe_times) appear as gold ticks on the Viewer timeline bar.
- **`tanova-cli --bench-1080p`:** new `Roto (feather=8)` row at 1920×1080 for both 1:1 and 1:2 Proxy.

### Fixed

- `dag.rs` `stamp_project_format_defaults`/`stamp_format_extent` now stamps `format_width`/`format_height` onto newly spawned `"Roto"` nodes at `(1920, 1080)` defaults.
- `GraphMirror` `AddNode` optimistic path stamps Roto format defaults from the project format.
- **Live-GUI panic fix:** eliminated all `.unwrap()`/`.expect()` calls in `tanova-ui/src/overlay.rs` `show_roto` — clicking empty space on a fresh `Roto` (`roto_data == ""`) no longer panics; a shape is created safely, vertex 0 is selected, and `NewPointTangent(0)` is latched.
- **Live-GUI drag hardening:** stale drag indices are reset when the selected node changes or `idx >= points.len()`; dragged logical coordinates are clamped to `[-fw..=2*fw, -fh..=2*fh]`; clicking outside `viewport_rect` (toolbar, timeline) never creates a Roto point.
- **PropertiesPanel fix:** `Roto` `opacity` renders as a `140px` `0.0..=1.0` slider; `feather` renders as a `0.0..=64.0` DragValue; the Shape Controls bar (`[Close/Open Shape]`, `[+Key/Del Shape Key]`, `[Clear Shape]`) is visible below the knob grid.
- **Canvas hint fix:** bottom-left shortcut pill now includes `O` (`Keys: R W C G B T M O . Z | ...`).

**Phase 10 — Linear ChromaKey Node & Source-Plate Eyedropper (Milestone 30).**

### Added

- **`tanova-render/src/chroma_key_raster.rs`:** linear color-difference `ChromaKey` engine with automatic Green/Blue/Red screen detection, halo-free screen-subtraction edge unmixing, fractional 2-pass separable morphological `dilate`/`erode`, seam-free 2-pass separable 3-sigma Gaussian `softness`, uniform-tile fast-skip and memory collapse (`1080p` ~30 ms `1:1` / ~14 ms `1:2` Proxy), and 5 diagnostic views (`final`, `status`, `alpha`, `despilled`, `source`). Post-softness `M` mask modes: `cut_inside` (default), `keep_inside`, `holdout` preserving source RGB.
- **`ChromaKey` cartridge (`tanova-nodes/src/chroma_key.rs`):** teal `NodeCategory::Keyer` header across Classic/Slate/Midnight themes, right-side purple `M` mask pin on the canvas, `K` canvas shortcut (Nuke muscle memory), `screen_color`/`screen_gain`/`screen_balance`/`clip_black`/`clip_white`/`dilate`/`softness`/`despill`/`despill_bias`/`premultiply`/`view`/`mask_mode` knobs, and a `1080p` green-screen benchmark row in `tanova-cli --bench-1080p`.
- **Properties Quick Controls:** `[Pick Screen]` toggle (cyan `[Picking... (Esc)]` highlight while active), `[Green]` preset (`[0.05, 0.70, 0.15, 1.0]`), `[Blue]` preset (`[0.05, 0.15, 0.70, 1.0]`), plus `ComboBox` dropdowns for `view` and `mask_mode`.
- **Non-undoable source-plate Viewer eyedropper:** `[Pick Screen]` switches the Viewer to the ChromaKey's upstream `"in"` plate via `KernelMessage::SetViewerNode` (zero `UndoStack` entries, no dirty flag), live `3×3` scene-linear averaging at `1:1`/`1:2`/`1:4` Proxy with `frame_proxy_scale`-aware sampling, an sRGB preview swatch pill near the cursor, single-step `SetKnob` undo on click, and clean `Esc`/selection-change restoration of the prior Viewer target.
- **Fixed `PropertiesPanel` `KnobValue::Color` swatch cross-knob bleed** and **RGB reset-to-zero on `A = 0.0` knobs** (e.g., `Grade` `offset`/`lift`/`blackpoint`) using per-node/knob widget IDs and 3-channel RGB color editing that preserves alpha and HDR values.

**Milestone 31 — Write Render Progress Dialog, Interruptible Export & Atomic EXR Resume.**

### Added

- **Interruptible Write export.** The kernel advances `ActiveWriteJob` one frame per tick and services control messages between frames. `StartWriteRender` and `CancelWriteRender` drive `WriteStarted`, `WriteProgress`, `WriteCancelled`, and `WriteFailed`. A shared `AtomicBool` and `RenderEpoch` allow cancellation during a DAG pull.
- **Nuke-style Render Progress Dialog.** The centered modal in `tanova-ui/src/render_dialog.rs` has Configure, Rendering, and Finished phases. It offers `[Write Range]`, `[Timeline]`, and `[Current]` presets, 1:1, 1:2, and 1:4 export, live progress, an ETA based on an exponential moving average of newly rendered frames, `Esc` cancellation, and `[Resume Remaining]`.
- **Sequence resume and disk-space preflight.** `resolve_write_output_path` and `FramePathResolver` share the output naming rules so `skip_existing` can skip nonempty frames before evaluating the graph. Unix free-space checks use `df -kP` when available.

### Fixed

- **EXR output integrity.** Each frame is encoded to a same-directory temporary file and atomically renamed into place. A failed encode or rename preserves the previous destination. Sequence patterns support `%d`, `%0Nd`, and arbitrary runs of `#`. Plain filenames use the same frame rounding as sequence patterns.
- **Viewer state during export.** The isolated export context preserves interactive `Time`, `ProxyScale`, and `RenderForExport` state on completion, cancellation, failure, and shutdown.
- **CI and dependency checks.** GitHub Actions runs on `v*-testing` branches and retains the Vulkan and Mesa headless dependencies and split `cargo-deny` matrix. The `deny.toml` allowlist satisfies all locked workspace dependency license expressions, including the bundled fonts.

### Known issues and limitations

- Cancellation cooperates with DAG evaluation. An EXR encode already underway finishes its atomic write before the job exits.
- Resume treats any nonempty destination file as complete. File contents and matching render settings are unverified.
- Free-space preflight is best effort. Filesystems can fill between the check and the write.

## [0.6.5] - 2026-11-26


**Phase 8 — Project Format Versioning, Atomic Save & Crash Recovery (Milestone 25).**

### Added

- **Schema versioning:** `TANOVA_SCHEMA_VERSION = 1` exported from `tanova-kernel`/`tanova-app`. `export_to_tcl` now writes `# tanova_schema 1` on line 2 of every `.tnv` (line 1 stays Nuke's `version 15.0 v5` so Nuke keeps loading).
- **Parser validation:** `parse_nk_script`/`load_nk_into_dag` read `# tanova_schema N`; `v == 0 || v > TANOVA_SCHEMA_VERSION` is rejected with `Unsupported Tanova schema version {v} (max supported: {})`. Missing header = `None` and loads normally (legacy `.tnv` / external `.nk`).
- **Recovery provenance:** `# tanova_recovery_source <path>` is parsed into `ParsedScript.recovery_source`; a restored crash session re-binds to this path, never to the hidden `autosave.tnv`.
- **`ParsedScript` gains `schema_version: Option<u32>` and `recovery_source: Option<PathBuf>`.**
- **`tanova_kernel::atomic_write_string`**: pure-std atomic write — hidden temp file in the same directory as the target, `create_new`, `write_all`, `flush`, `sync_all`, drop handle, `rename`, best-effort `remove_file` of the temp on failure (avoids `EXDEV` cross-filesystem renames).
- **`KernelMessage::WriteAutoSave`** for idle background crash-recovery snapshots.
- **`tanova-app` recovery fields:** `recovery_dir` (`Some` only in live desktop startup; `None` in headless/tests), `last_user_action`, `last_auto_save`, `recovery_snapshot_path`, `pending_recovery`, `pending_post_save`, `save_in_flight`.
- **Centered ASCII "Crash Recovery" modal** (Restore / Discard) offered before file/unsaved modals.
- **`on_exit` shutdown hook** removes any pending recovery snapshot.

### Changed

- **Save is confirmed-only:** `execute_save_to_path` no longer sets `script_path` or `is_dirty = false`; only `ScriptSaved` applies them. Follow-up actions (`pending_post_save`) run only after `ScriptSaved`.
- **`SaveScript` uses `atomic_write_string`** (same-directory atomic write) instead of `std::fs::write`.
- **Failed `SaveScript`** emits `ScriptError` plus `DirtyStateChanged { is_dirty: undo_stack.is_dirty() }` and does NOT call `mark_saved()`, so a failed save leaves the project dirty.
- **`WriteAutoSave`** never calls `mark_saved()`, never changes `is_dirty`, never triggers `render_viewer()`.
- **Auto-save gating:** idle ≥ 3 s, min interval 30 s, not dragging, no modal/pending recovery, not already saving.
- Existing save tests now pump until `ScriptSaved` confirms clean state.

### Fixed

- `export_to_tcl` line 1 kept as `version 15.0 v5\n`; schema marker inserted on line 2.

**Phase 8 — Real GUI RAM Budget, Cooperative Eviction & 1080p Speed Gate (Milestone 26).**

### Added

- **Real GUI `MemoryGovernor` cap:** `recommended_gui_memory_cap_bytes()` auto-scales to `1.0 GiB` on systems with ≤8.5 GiB RAM (parsed from `/proc/meminfo` on Linux) and `2.0 GiB` otherwise; desktop `KernelHandle` boots with this cap instead of `usize::MAX`.
- **Cooperative cache eviction:** `Dag::pull` evicts the lowest-priority cached entry when a `MemoryExceeded` error occurs, retrying evaluation; the cache also pre-evicts above 75% of the governor cap so heavy nodes can allocate tiles.
- **`DiskCache::clear()`** drops cached `Arc<Raster2D>`s and releases their `MemoryPermit`s cleanly.
- **`KernelMessage::PurgeCache`** purges the DAG cache and any injected external cache, emitting `KernelEvent::MemoryStats`.
- **`KernelEvent::MemoryStats`** (`allocated_bytes`, `max_bytes`) emitted after renders, `NewScript`, `ReplaceDag`, `ExecuteWriteNode`, and `PurgeCache`.
- **`KernelEvent::PerfSnapshot(Vec<NodePerfSample>)`** emitted after each `render_viewer()` frame with per-node `(node, eval_us, from_cache)` timings.
- **`ExternalCachePurger`** lets `tanova-app` inject a disk-cache purge closure without `tanova-kernel` knowing about `tanova-io`.
- **`tanova-render/src/pool.rs`:** `worker_thread_count()` (`N - 2`, clamped `1..=6`) and `parallel_map_ordered()` using pure `std::thread::scope`, zero `unsafe`.
- **Parallel tile ops:** `defocus_raster`, `perspective_warp_raster`, `grade_raster`, `merge_raster` (CPU path), and `blur_padded_rgba` (heavy blurs) parallelize across tiles/rows with pixel-identical output.
- **Top-bar RAM meter:** compact pure-ASCII `RAM {:.0}/{:.0}M ({}%)` readout with hover tooltip and a `[Purge]` button sending `KernelMessage::PurgeCache`.
- **Per-node timing heat bar:** 2.5 px performance heat bar on node cards (green/amber/coral) plus tiny `1.2ms`/`C` text when zoomed ≥ 0.75; exposed via `GraphMirror::node_perf`.
- **`tanova-cli --bench-1080p`:** 1920×1080 speed benchmark gate for Grade, Blur, Defocus, CornerPin2D, Glow on a 40-tile CheckerBoard2 source under the 2.0 GiB cap.

### Changed

- **`MemoryGovernor`** is no longer `usize::MAX` in the GUI; the desktop app uses `recommended_gui_memory_cap_bytes()`.
- **`Dag::evaluate_pull`** now records per-node perf samples internally, retrievable via `Dag::take_perf_samples()`.
- **Repo hygiene & CI:** Fixed `Cargo.toml` repository URL (`tanova/tanova` → `GMNEdits/Tanova`), added root `LICENSE-MIT` and `LICENSE-APACHE`, added `deny.toml` (cargo-deny license/advisory checks), and added `.github/workflows/ci.yml` (fmt, clippy, test, headless checks).

**Phase 8 — Full-Res-Safe Viewer Proxy & Remaining Cleanup (Milestone 27).**

### Added

- **Viewer Proxy:** `1:1`, `1:2`, and `1:4` Viewer Proxy modes from the Viewer toolbar; `Ctrl+P` toggles between full and half resolution; an amber `PROXY 1:2` / `PROXY 1:4` badge identifies proxy mode; all spatial knobs, keyframes, radii, and Viewer handles remain in full-resolution logical units while the engine scales math via `proxy_scale`; `Write` always exports at `1:1` without changing the interactive proxy mode.
- **Proxy-aware evaluation:** Sources and spatial ops render fewer pixels without changing knobs or keyframes; `Read` retains full-resolution EXRs in the disk cache; DAG cache entries are distinct by scale (`ProxyScale` hashed into `OpHash`).
- **Direct-slice + parallel `to_top_left_rgba8_with_view`:** display conversion borrows tile pointers once per row, uses a uniform-run fast-path, and parallelizes across scanline chunks via `std::thread::scope` for frames ≥ 512×512 pixels — byte-for-byte identical to the naive reference across all display transforms and channel soloing modes.
- **`tanova-cli --bench-1080p`:** compares full and half-resolution CPU pulls against the same logical scene, plus a `Display RGBA8 (1920x1080)` row.

### Changed

- **Layout-only `MoveNode` render skip:** canvas node drags no longer trigger a Viewer render or texture upload when no frame changed; `ViewerPanel` dedupes repeated identical `Arc<Packet>` uploads.
- **Surgical downstream cache invalidation:** `AddNode` never invalidates existing nodes; `ConnectEdge`/`DisconnectEdge` invalidate only downstream; `SetKnob`/`SetKnobCurve`/`SetDisabled` invalidate only the edited node's downstream; `Batch` applies recursively — so spawning/wiring `Write` preserves upstream cache entries.
- **`1920×1080` knob fix:** `Constant`, `CheckerBoard2`, `Ramp`, `Reformat`, and `Crop` now honor explicitly-authored `format_width`/`format_height`/`box_max` knobs instead of hijacking them to the project format; project format only applies when callers supply it through `EvalContext` without authoring knobs.
- **`CornerPin2D` upstream format inheritance:** auto-chaining below a node stamps `to1`–`to4` to the upstream format; new `[Set to Input]` button in Properties snaps corners to the upstream format.
- **Top-bar `1280px` fit:** `RAM` and `Purge` restored to the right edge; variable-width project badge truncated with hover tooltip; `"Export status"` removed from the top bar; export confirmation pill (`Exported Nf`) shown on the bottom-left dock tab bar with full path on hover.
- **Unused `RamCache` removed:** `Dag.cache` is the single canonical cache abstraction.
- **Repo hygiene & CI:** Fixed `Cargo.toml` repository URL (`tanova/tanova` → `GMNEdits/Tanova`), added root `LICENSE-MIT` and `LICENSE-APACHE`, added `deny.toml` (cargo-deny license/advisory checks), added `.github/workflows/ci.yml` (fmt, clippy, test, headless checks).
- **`README.md`:** Rewritten as the `v0.6.5` landing page with highlights, 28-node table, architecture summary, Windows/Linux build guides, limitations, and license/trademark notice.

### Fixed

- **Milestone 25:** Nuke-safe `# tanova_schema 1` header on `.tnv` exports; same-folder pure-std atomic save (`create_new` + `rename`); confirmed-only dirty state so save failures keep the project dirty; idle background auto-save (`request_repaint_after`, 0% idle CPU); Crash Recovery modal (Restore / Discard) with clean-exit snapshot removal.
- **Milestone 26:** Real 1–2 GiB auto-scaled GUI `MemoryGovernor` cap; cooperative `Dag` cache eviction (evicts lowest-priority entry on `MemoryExceeded`, retries once); `DiskCache::clear()` releases `MemoryPermit`s; `PurgeCache` + live top-bar `RAM` meter & `Purge` button; safe `N - 2` `std::thread::scope` tile multi-threading; per-node timing heat bars + non-blocking hover tooltips (`egui::Area`, `interactable(false)`); direct-slice `extract_padded_tile` / `gather_grade_inputs` / `gather_merge_inputs`; `defocus_raster` clipped to `tile_bbox ∩ output_bbox` with prefix-sum rows restricted to the active band; `--bench-1080p` speed gate.

## [0.6.0] - 2026-11-22

**Phase 7 — Studio Compositing, Spatial Warping & Curve Editor (Milestones 23–24).** Ships an Interactive Curve Editor tab, Node Graph Minimap, projective 4-point homography `CornerPin2D`, optical circular/anamorphic disk `Defocus`, `Mirror`/`Ramp`/`Glow` cartridges (**29 total**), and live-GUI responsiveness fixes for continuous knob/handle dragging.

### Added

- **Milestone 23 — Interactive Curve Editor tab (`tanova-ui`, `tanova-app`):**
  - New `CurveEditorPanel`: a bottom-left tab (`[Node Graph]` | `[Curve Editor]`) that edits the `{curve ...}` keyframe curves of the selected node.
  - Toolbar with `[Fit]` (auto-scales the view to all keys with safe minimum spans), interpolation buttons `[Smooth]` / `[Linear]` / `[Constant]` for the selected key, and `[Del Key]` to remove it.
  - Left sidebar lists all animated `(knob_name, channel_index)` curves on the selected node, color-coded by channel (Red, Green, Blue, Alpha, Scalar Gold).
  - Interactive spline plot (`egui::Painter`): recessed dark background, labeled frame/value gridlines, orange playhead line, polyline curve traces, and clickable/draggable keyframe markers.
  - In-place keyframe dragging mutates the key's `frame`/`value` directly (no ghost keys left behind), re-sorts keys ascending by frame, emits `UndoableCommand::SetKnobCurve`, and requests a repaint each frame.
  - Middle-mouse drag pans; mouse wheel zooms around the cursor with safe minimum span clamps.
  - `TanovaApp::fold_event` extends the mirror-protection guard with `|| self.curve_editor.is_dragging_key()` so dragging a keyframe never snaps back from stale kernel echoes.

- **Milestone 23 — Node Graph Minimap (`tanova-ui`, `tanova-app`):**
  - `CanvasState.show_minimap` (default `false`) plus a pure-ASCII `[Map]` toggle in the Node Graph header bar next to `zoom XX%`.
  - When enabled, a `170 x 110` semi-transparent dark inset in the bottom-right corner draws category-colored node rectangles (orange outline for selected) and a translucent viewport indicator.
  - Input priority: pointer interaction inside the minimap is checked before canvas panning, node hit-testing, or box selection, so clicking/dragging inside the minimap pans `state.pan` to center the clicked world point without dragging nodes or starting box selection underneath.

- **Milestone 24 — `CornerPin2D` & `Defocus` cartridges + Phase 7 UI integration (`tanova-nodes`, `tanova-kernel`, `tanova-parse`, `tanova-ui`, `tanova-app`):**
  - New `"CornerPin2D"` cartridge: one input, four corner knobs (`to1`–`to4`) stored as `Color([x, y, 0, 0])`, plus an `invert` knob. Solves a `Mat3x3` homography from the input's source quad to the destination quad and warps via `perspective_warp_raster`. Zero-copy identity fast path, OOM-safe clamped output bbox, and `serialize_to_tcl` round-trip.
  - New `"Defocus"` cartridge: two inputs (main + optional `mask` on `PortId(1)`), `defocus` radius, `aspect`, and `mix` knobs. Blurs via `defocus_raster` with an anti-aliased elliptical disk kernel; non-RGBA AOVs pass through by `Arc` clone.
  - New `CornerPin2D` Viewer overlay: a translucent orange wireframe quad connecting four labeled handles, using the same forward/inverse image mapping as the pixel HUD. Handle presses take priority over panning; absolute pointer drags emit `SetKnob`, or an atomic knob/curve auto-key batch for animated corners at the playhead. `TanovaApp::fold_event` protects the mirror with `|| self.viewer.is_dragging_overlay()`.
  - `Ramp` added to the 0-input `GENERATORS` list so `.nk`/`.tnv` loading never auto-connects an upstream pipe.
  - `ProjectFormat` stamping: `Ramp`'s `p1` corner and `CornerPin2D`'s `to2`–`to4` corners are stamped onto the project format when freshly spawned at defaults.
  - Theme categories: `Ramp` → `Color`; `Mirror` / `CornerPin2D` → `Transform`; `Glow` / `Defocus` → `Filter`.
  - Spawn menus and port counts: all five Phase 7 cartridges appear in context menu / Tab search / `+ Add Node`. `Ramp` → 0 inputs, `Mirror` / `CornerPin2D` → 1 input, `Glow` / `Defocus` → 2 inputs.
  - Inspector controls: `p0` / `p1` (Ramp) and `to1`–`to4` (CornerPin2D) render as clean 2D X/Y `DragValue` rows (never RGBA pickers); `ramp_type` renders as a `ComboBox` with `linear` / `smooth` / `plinear`.
  - 29 total registered cartridges (27 + `CornerPin2D` + `Defocus`).

### Changed

- **`defocus_raster` replaced brute-force O(R²) disk convolution with exact O(R) row-prefix-sum convolution (`tanova-render`):** for each kernel row `dy`, the anti-aliased elliptical weight equals `1.0` across a single contiguous interior chord (collapsed to one prefix-sum subtraction per output pixel) plus at most a few feathered edge taps. `f64` prefix sums per padded row guarantee zero catastrophic cancellation on HDR pixels. 15x–20x speedup with mathematically identical bokeh (verified within `1e-5` against a naive O(R²) reference).

- **`perspective_warp_raster` builds a borrowed per-channel tile-pointer grid (`tanova-render`):** eliminates per-tap `HashMap` lookups by precomputing `Vec<Option<&Arc<TileBuffer>>>` indexed by `(ty - min_ty) * grid_w + (tx - min_tx)`. Bilinear sampling is now O(1) slice indexing: `TileBuffer::Uniform(v)` returns `v` immediately; `TileBuffer::Dense(buf)` indexes `buf[ly * TILE_SIZE + lx]` directly. Keeps pixel-identical output, uniform-tile fast path, and zero-copy non-RGBA AOV preservation.

- **`kernel_loop` anti-starvation guard for continuous `SetKnob` streams (`tanova-kernel`):** tracks `consecutive_preemptions: u32` (reset to `0` on `RenderOutcome::Completed` or empty/no viewer). On `Preempted`, drains `cmd_rx.try_recv()` through `coalesce_batch` so the retry renders the newest state instead of stale values. When `consecutive_preemptions >= 1`, runs `render_viewer` with a fresh unshared `RenderEpoch::new()` — guaranteeing at most one render is ever preempted before a live frame completes and emits `FrameReady`. `coalesce_batch` collapses consecutive `SetKnob` commands for the same `(node_id, name)` while preserving `UndoStack` undo behavior (`Ctrl+Z` restores the original pre-drag value).

- **Clean `KernelHandle::drop` / `shutdown` epoch bump (`tanova-kernel`):** bumps `self.render_epoch.bump()` before sending `KernelMessage::Shutdown` so any in-flight preemptible render aborts immediately instead of blocking `join()` on window close.

- **`DefocusNode::evaluate` non-finite knob guard (`tanova-nodes`):** returns the input unchanged when `radius`, `aspect`, or `mix` are non-finite before passing to `defocus_raster`.

- **Defocus UI `DragValue` clamping (`tanova-ui`):** `defocus` clamped to `0.0..=24.0` and `aspect` clamped to `0.25..=4.0` so dragging never produces non-finite or out-of-range values while keeping continuous live emission during `response.dragged()`.

### Fixed

- **CornerPin2D handle drag froze image until cursor paused (`tanova-kernel`, `tanova-render`):** continuous `SetKnob` streams from live handle dragging no longer starve `render_viewer`. The anti-starvation guard guarantees at most one render is abandoned before a live `FrameReady` completes, so the warped image updates smoothly on every drag frame even without releasing the mouse button.

- **Defocus `DragValue` updated only on mouse release (`tanova-render`, `tanova-app`, `tanova-nodes`):** `defocus_raster` previously performed O(TILE_PIXELS) `extract_padded_tile` allocations per tile inside the pixel loop when the alpha channel was non-uniform, hanging the worker thread for hundreds of milliseconds on a `256x256` checkerboard. The alpha padded tile is now pre-extracted once per tile (never per pixel), and the O(R) prefix-sum convolution completes in milliseconds, so continuous `defocus`/`aspect` knob drags produce a fresh blurred frame every 16 ms. The app tracks `in_flight_knob_edits > 0` / active drags and calls `ctx.request_repaint_after(16ms)` so `FrameReady` texture uploads land the instant the worker finishes.

- **Window close hung on `KernelHandle::drop` / `worker.join()` (`tanova-kernel`):** `KernelHandle::drop()` and `shutdown()` now bump `render_epoch` before sending `Shutdown`, so an active render aborts right away and the worker exits cleanly in milliseconds.

- **`defocus_raster` panicked on non-finite knob values (`tanova-render`, `tanova-nodes`):** guards against `!radius.is_finite()`, `!aspect.is_finite()`, `!mix.is_finite()` before clamping, returning the input unchanged for non-finite values.

### Known Limitations

- **No auto-save or crash recovery:** The Milestone 14 unsaved-changes guard prompts on close, but there is no periodic auto-save. A crash or kill loses all work since the last manual `Save`/`Save As`.
- **Sequence render has no resume / checkpoint:** The Milestone 16 `Write` sequence render reports `WriteFrameRendered` (`frame of first..last`) and `WriteCompleted`, but if a render is interrupted there is no checkpoint; re-running always restarts from frame `first` of `first..=last`.
- **Color management lacks OpenColorIO integration:** OpenEXR files are read, processed, and displayed in the Viewer as raw linear data without display transforms (e.g., sRGB/ACES).
- **Graph parallelism is single-threaded:** Branch evaluation in `Dag::pull` is currently single-threaded; large multi-branch graphs cannot parallelize across CPU cores.
- **File browser filters to supported extensions only:** File dialogs only surface `.tnv`, `.nk`, and `.exr` files (via `is_supported_script_file` / `is_supported_exr_file`). There is no "all files" mode and no recently-opened scripts list.

## [v0.5.0] - 2026-11-19

**Phase 6 — Production Compositing Engine (Milestones 20–22).** Ships 13 new cartridges (**24 total**), a bounded GreedyDual-Size DAG cache, viewer display transforms with `R`/`G`/`B`/`A` soloing, demand-driven `upstream_inputs` routing with temporal nodes, `TransformChain` matrix concatenation, and a live `{curve ...}` keyframe animation engine with a full-width timeline scrubber.

### Added

- **Milestone 20 — Viewer Display Transforms & Channel Soloing (`tanova-render`, `tanova-ui`):**
  - New `DisplayTransform` (`Linear`, `sRGB`, `Rec.709`, `ACES`) and `ViewerChannel` (`Rgba`, `R`, `G`, `B`, `A`) enums, re-exported from `tanova-render`.
  - `Raster2D::to_top_left_rgba8_with_view` applies gain/gamma to RGB, the selected display transform (sRGB OETF, BT.709 OETF, or ACES filmic + sRGB), then channel soloing.
  - `ViewerPanel` stores `pub display_transform` (default `Linear`) and `pub channel` (default `Rgba`); both are tracked in the texture dirty flag so changes upload immediately even while playback is paused.
  - Viewer toolbar: channel solo buttons `[RGBA] [R] [G] [B] [A]` (highlighting the active channel) and a `Display transform` combo box (`Linear`, `sRGB`, `Rec.709`, `ACES`).
  - Pointer-scoped `R`/`G`/`B`/`A` hotkeys toggle channel soloing only when the pointer is inside the viewer viewport and no widget owns the keyboard — never conflicting with canvas node spawning. `NodeCanvas::over_canvas` now requires the pointer over the canvas rect, so hovering the viewer never spawns a `Read`/`Grade`/`Blur` node.

- **Milestone 20 — Core Color/Alpha Cartridges & UI Integration (`tanova-nodes`, `tanova-ui`):**
  - New `"Premult"` cartridge: premultiplies RGB by a selected alpha plane (`rgba.alpha` / `depth.Z` / `none`) with a `mix` knob; `PropertiesPanel` renders a `ComboBox` for its `alpha` knob.
  - New `"Unpremult"` cartridge: divides RGB by a selected alpha plane (`rgba.alpha` / `depth.Z` / `none`) with a `mix` knob; `PropertiesPanel` renders a `ComboBox` for its `alpha` knob.
  - New `"Invert"` cartridge: inverts selected channels (`rgb` / `rgba` / `alpha` / `none`) with a `mix` knob; `PropertiesPanel` renders a `ComboBox` for its `channels` knob.
  - New `"ColorCorrect"` cartridge: `saturation`, `contrast`, `gamma`, `gain`, `offset`, `unpremult`, and `mix` knobs.
  - All four cartridges map to `NodeCategory::Color`, so they render the category header band color across `Classic`, `Slate`, and `Midnight` themes; they appear in the `+ Add Node` dropdown, right-click context menu, and `Tab` quick-search.

- **Milestone 21 — Demand-Driven `upstream_inputs` Routing, Temporal Hooks & Pipe Splicing (`tanova-kernel`, `tanova-ui`):**
  - New `NodeTrait::upstream_inputs` default method: a cartridge declares exactly which connected ports to pull and the `EvalContext` for each. The default still pulls every connected port with the caller's context, so existing cartridges are unchanged.
  - `Dag::pull` now honors `upstream_inputs` (and bypassed nodes pull only `PortId(0)`), assembling per-port inputs from just the requested branches, so an unselected `Switch` branch is never evaluated and never invalidates the active branch.
  - `CacheEntry` records its `node_id`, so multi-frame `TimeOffset` entries can be invalidated by owner.
  - `Switch` pin geometry: input `0` on the top edge, input `1` on the left `A` edge, with `0` / `1` labels; the cartridge accepts two inputs.
  - Canvas `Shift+X` swaps `PortId(0)` and `PortId(1)` on every selected multi-input node as one `Batch`, so a single `Ctrl+Z` swaps the pipes back.
  - Dragging a single unconnected node onto a Bezier wire splices it into that pipe: the release emits one `Batch` of `MoveNode` + detach + two connects, so one `Ctrl+Z` unsplices and returns the node.

- **Milestone 21 — `Switch`, `TimeOffset` & `FrameHold` Cartridges (`tanova-nodes`, `tanova-ui`):**
  - New `"Switch"` cartridge: two inputs (`0` / `1`) and a `which` knob; `upstream_inputs` requests only the selected port, so the unselected branch is never pulled, evaluated, or hashed. `evaluate` is a pure pass-through of the selected packet.
  - New `"TimeOffset"` cartridge: `time_offset` rewrites the upstream `EvalContext` time to `t - offset`, so a positive offset delays the clip with zero pixel work in `evaluate`.
  - New `"FrameHold"` cartridge: `first_frame` always requests that single upstream frame, freezing the clip for downstream nodes.
  - `Switch` maps to `NodeCategory::Merge`; `TimeOffset` / `FrameHold` map to `NodeCategory::Filter`; all three appear in the `+ Add Node` menu, right-click context menu, and `Tab` quick-search. `Saturation` and `Clamp` now report their optional mask input.

- **Milestone 21 — `Crop`, `Clamp` & `Saturation` Cartridges (`tanova-nodes`, `tanova-ui`):** merged from `codex-nodes`.
  - New `"Clamp"` cartridge: per-channel `minimum` / `maximum` with independent enables and a masked `mix`.
  - New `"Saturation"` cartridge: `saturation`, luminance `mode` (`Rec709` / `Average` / `Maximum`), `unpremult`, and a masked `mix`.
  - New `"Crop"` cartridge: `box_min` / `box_max`, `reformat`, and `intersect`, sharing interior AOV tiles with the input.
  - `Clamp` and `Saturation` map to `NodeCategory::Color` and render their mask port; `Crop` maps to `NodeCategory::Transform`. The properties bin edits `box_min` / `box_max` as clean `X` / `Y` coordinates (never RGBA swatches) and offers a `mode` combo box for `Saturation`.

- **Milestone 22 — Nuke `{curve ...}` Keyframe Parser (`tanova-parse`):** merged from `kilo-parse`.
  - New `AnimationCurve` / `Keyframe` / `InterpMode` types with Nuke-compatible smooth (Hermite), linear, and constant (hold) segments, plus frame-sorted evaluation and TCL serialization.
  - `NkNode` collects `curves: HashMap<String, Vec<AnimationCurve>>`; an animated knob accepts both a single `{curve ...}` channel and a nested `{{curve ...} {curve ...} 1 1}` multi-channel tuple, coercing the frame-1.0 value into the schema knob type.

- **Milestone 22 — Live Keyframe Animation Engine (`tanova-kernel`, `tanova-parse`, `tanova-ui`, `tanova-app`):**
  - `DagNode` stores `curves: BTreeMap<String, Vec<AnimationCurve>>` (one curve per channel, deterministic order). `DagNode::evaluated_knobs_at(frame)` resolves Float/Int from channel 0, Color per channel with a channel-0/base fallback, and leaves statically stored knobs untouched.
  - `Dag::pull` now injects the frame-resolved knobs into the node's `EvalContext`, and `hash_node` hashes those resolved values, so scrubbing a `{curve}` produces a distinct cache entry per frame.
  - `export_to_tcl` writes `{curve ...}` for animated knobs (nested tuples for multi-channel colors) and the plain static scalar otherwise; `load_nk_into_dag` copies parsed curves onto the `DagNode`, so animation survives a save/load round trip.
  - New `UndoableCommand::SetKnobCurve { node, name, curves, previous }` with an exact inverse; applying it updates the node curves and invalidates downstream cache entries.
  - Properties bin `[Key]` controls: blue `[K]` when a key sits on the current frame, teal `[+K]` when the knob is animated but interpolated, and a neutral `[+K]` when it is static. Clicking toggles a key at the current frame; editing an animated knob auto-keys the new value.
  - Timeline draws gold keyframe ticks on the frame slider and adds `[< Key]` / `[Key >]` buttons that jump the playhead to the previous/next keyframe (selected node's keys, or every node's keys when nothing is selected).
  - `GraphMirror` mirrors curve state from `KernelEvent`s and exposes `keyframe_times(selected)`; the app syncs `PropertiesPanel::current_frame` from the timeline each frame.

- **Milestone 22 — Full-Width Timeline Scrubber, Live Animated Properties & Merged Cartridges (`tanova-kernel`, `tanova-parse`, `tanova-nodes`, `tanova-ui`, `tanova-app`):**
  - New full-width custom scrubber track: recessed rail, 5/20-frame ruler ticks with frame numbers, gold keyframe ticks, and an orange playhead. The playhead and keyframe ticks share one `frame_to_x` mapping, so a key on the current frame lines up exactly.
  - Added a compact frame `DragValue` and kept `[< Key]` / `[Key >]` navigation; clicking or dragging anywhere on the rail scrubs the playhead and emits `SetTime`. The `TIMELINE_HEIGHT` reservation is unchanged, so the viewer panel keeps avoiding the egui 0.37 panel-growth feedback loop.
  - `PropertiesPanel` displays the frame-resolved value of every Float/Int/Color knob via `effective_knob_value`; `mix` renders as a `0.0..=1.0` slider.
  - Editing an animated knob auto-keys the new value and emits one `Batch([SetKnob, SetKnobCurve])`, which the kernel coalesces inside its 400 ms window so a drag stays a single undo step. Consecutive `SetKnobCurve` and knob `Batch` edits also coalesce.
  - `Dag` tracks the last evaluated frame; applying `SetKnobCurve` syncs the knob's static fallback to that frame, and the kernel invalidates downstream caches and re-renders for `SetKnobCurve` and batches containing it.
  - The properties banner stays pinned above a `ScrollArea::vertical().auto_shrink([false, false])` around the knob grid, so the node identity and bypass control never scroll away.
  - Wired the merged `Reformat`, `CheckerBoard2`, and `Shuffle` cartridges into the canvas, category colors, spawn menus, and properties bin (`resize` and per-channel selector combo boxes); `CheckerBoard2` is a zero-input generator.
  - The canvas bottom-left shortcut hint now sits on a framed dark pill so it no longer collides with node labels.

- **Thirteen new cartridges — 24 total (`tanova-nodes`):** `Premult`, `Unpremult`, `Invert`, `ColorCorrect`, `Switch`, `TimeOffset`, `FrameHold`, `Clamp`, `Saturation`, `Crop`, `Reformat`, `CheckerBoard2`, and `Shuffle` join the existing 11 cartridges for **24 self-registering nodes** in total.

- **Two-pass separable GPU/CPU Gaussian `Blur` (`tanova-nodes`, `tanova-render`):** `blur.wgsl` and the CPU fallback run a horizontal 1D pass into an intermediate buffer followed by a vertical 1D pass, so the cost is `2 * (2 * radius + 1)` samples per pixel instead of the full 2D kernel. Both paths stay bit-compatible with the previous 2D Gaussian (`separable_blur_matches_2d_gaussian_and_gpu_parity`), and the storage-buffer path still handles aprons larger than 3 MB.

- **Test isolation and regression coverage:**
  - `GPU_TEST_LOCK` serializes every GPU-backed app test through `test_gpu()`, so parallel `cargo test` runs no longer race on the shared `wgpu` device/adapter.
  - `animated_slider_scrubbing_timeline_emits_zero_phantom_keys` (`tanova-ui`): scrubs frames `1..=30` across an animated `mix` knob with no pointer input and asserts zero `Execute` messages.
  - `mix_slider_drag_emits_continuous_monotonic_updates_before_release` (`tanova-ui`): presses the `mix` rail inside a narrow, scrollable properties column, then walks the pointer right over five frames without releasing the button (drifting above/below the rail) and asserts every intermediate frame emits a strictly newer value that tracks the pointer.
  - `optimistic_batch_updates_both_knob_and_curve_without_snapback` and `stale_knob_echo_cannot_roll_the_mirror_back_while_edits_are_in_flight` (`tanova-app`): cover optimistic `Batch([SetKnob, SetKnobCurve])` mirroring and stale-echo rejection.
  - `batch_drain_coalesces_consecutive_auto_key_batches` (`tanova-kernel`): three auto-key batches collapse to one message carrying the newest value and curves.
  - `set_time_is_only_sent_when_the_whole_frame_changes` and `every_theme_paints_a_visible_slider_rail_and_trailing_fill` (`tanova-ui`): cover `SetTime` deduplication and per-theme rail/trailing-fill contrast.

### Changed

- **Bounded GreedyDual-Size cache replaces the unbounded DAG RAM map (`tanova-kernel`):**
  - The cache is now bounded and cost- and recency-aware, keyed by `OpHash` (`max_cache_entries` defaults to 64, `global_clock` drives recency).
  - Cache entries track `cost_us` (evaluation time measured with `std::time::Instant` around `evaluate_with_airbag`, floored at 1 us) and `priority` (`global_clock + cost_us` on insert and on every hit).
  - `Dag::pull` refreshes a hit entry's priority so actively scrubbed nodes stay hot; on insert, when the cache is full, the lowest-priority entry is evicted and `global_clock` advances to the victim's priority.
  - New `Dag::set_max_cache_entries`, `Dag::cache_len`, and `Dag::clear_cache` (which also resets `global_clock`); `invalidate_downstream` behavior is unchanged.
- **`OpHash` hashes only the pulled inputs (`tanova-kernel`):** the op hash covers only the ports selected by `upstream_inputs` plus the node's frame time, so an unselected `Switch` branch cannot invalidate the active branch.
- **Downstream invalidation is per-node (`tanova-kernel`):** `invalidate_downstream` now drops every cache entry owned by a downstream node (not just the last hash), keeping multi-frame `TimeOffset` entries from serving stale frames.
- **`TransformNode` concatenates through `TransformChain` (`tanova-nodes`):** contiguous transforms fold into one `Mat3x3` chain and resample once from the original source, returning it untouched when the combined matrix is identity, which preserves sharpness across scale-down/scale-up pairs.
- **`tanova-nodes` module surface (`tanova-nodes`):** `tanova-nodes/src/lib.rs` is now a pure module/re-export surface; the shared `map_color_tiles` helper moved into `tanova-nodes/src/util.rs`.
- **Curve types moved into the kernel (`tanova-kernel`, `tanova-parse`):** `AnimationCurve`, `Keyframe`, and `InterpMode` now live in `tanova-kernel::types` and are re-exported from the kernel; `tanova-parse::curve` aliases the kernel types and keeps only the Nuke parser.
- **Display conversion delegates (`tanova-render`):** `to_top_left_rgba8` and `to_top_left_rgba8_with_display` delegate to `to_top_left_rgba8_with_view` with `Linear` / `Rgba` and remain byte-identical.
- **Timeline widget (`tanova-ui`):** the 100 px `egui::Slider` that collapsed the 100-frame timeline into a tiny stub is replaced by the full-width custom scrubber, with `TIMELINE_HEIGHT` unchanged.
- **Animated knob values (`tanova-ui`):** the properties bin now shows the frame-resolved value of animated knobs instead of the static base value, and `mix` uses a `f64` slider end-to-end.

### Fixed

- **Phantom auto-keyframes while scrubbing or playing (`tanova-ui`):** an animated `mix` slider no longer authors a key per frame. The slider now uses `f64` end-to-end (the old `f32` round-trip plus `fixed_decimals(2)` re-rounded the bound value every frame, so `response.changed()` fired on every interpolated value), and knob edits are only emitted when the widget saw real pointer/keyboard input **and** the value actually differs from the frame-resolved value. `[Key]`/`+K` toggles and non-animated knobs are unchanged, and typing into a knob still commits normally.

- **Invisible slider rails and mid-drag snap-back (`tanova-ui`, `tanova-app`):** every theme palette now carries a `widget_bg` track color with clear luminance contrast against `panel_bg` (previously `widgets.inactive.bg_fill` was set to the panel color, so the rail vanished and only a floating thumb showed), hover/press steps brighten from the same track color, and `visuals.slider_trailing_fill` lights the filled part of the rail. The properties grid reserves `140px` of slider travel, requests a repaint while a knob is dragged, and the app drops stale kernel `Applied` echoes for knob commands while a drag is in flight so the thumb never snaps back under the cursor.

- **Laggy timeline scrubbing and playback (`tanova-ui`, `tanova-app`, `tanova-kernel`):** `SetTime` is only sent when the whole frame changed (deduplicated in `ViewerPanel` and again in `TanovaApp::dispatch`), consecutive `SetTime` messages are coalesced by the kernel's batch drain so only the newest requested frame renders, and the UI requests repaints while the timeline is playing or being scrubbed instead of waiting on pointer motion.

- **Mix slider froze mid-drag and jumped to the release position (`tanova-ui`, `tanova-app`, `tanova-kernel`):** the properties bin disables drag-to-scroll on its `ScrollArea` (a horizontal drag could be interpreted as a scroll gesture), pins the `mix` widget to a stable id, and fixes the readout width with `custom_formatter("{value:.2}")` instead of `fixed_decimals` (which mutated the bound value). The kernel now keeps draining and applying messages **until its queue is empty** and then renders once, instead of paying one GPU render per drag frame, and it retires a burst of auto-key `Batch([SetKnob, SetKnobCurve])` messages in the same drain. `TanovaApp::dispatch` bumps the shared `render_epoch` for knob and time updates so a render already running for an older value is abandoned, and `render_viewer` keeps the last good image when a render is preempted instead of blanking the viewer. The app additionally tracks `in_flight_knob_edits` and refuses to fold a knob `Applied` echo back into the mirror while edits are outstanding or a drag is live, so an intermediate drag step can never roll the thumb backward.

- **Viewer `Display transform` combo box showed a blank closed button (`tanova-ui`):** the combo box now sets `.selected_text(...)` from a `DisplayTransform` label helper, so the active transform (`Linear`, `sRGB`, `Rec.709`, or `ACES`) is always visible without opening the dropdown.

- **CornerPin2D handle drag froze the image until cursor paused (`tanova-kernel`, `tanova-render`):** continuous `SetKnob` streams from live handle dragging no longer starve `render_viewer`. `kernel_loop` tracks `consecutive_preemptions`, drains `cmd_rx.try_recv()` through `coalesce_batch` before each retry so the newest state renders first, and switches to a fresh unshared `RenderEpoch` after one preemption — guaranteeing at most one render is abandoned before a live `FrameReady` completes. `perspective_warp_raster` now builds a borrowed per-channel tile-pointer grid (`Vec<Option<&TileBuffer>>`) for O(1) bilinear sampling instead of per-tap `HashMap` lookups, keeping zero governor bytes on identity and zero-copy non-RGBA AOVs.

- **Defocus DragValue updated only on mouse release (`tanova-render`, `tanova-app`, `tanova-nodes`):** `defocus_raster` now uses an exact O(R) `f64` row-prefix-sum disk convolution (interior chord collapsed to one prefix-sum subtraction per row plus feathered edge taps), a 15x–20x speedup over brute-force O(R²) taps, so continuous `defocus`/`aspect` knob drags produce a fresh blurred frame every 16 ms. The kernel tracks `in_flight_knob_edits > 0` / active drags and calls `ctx.request_repaint_after(16ms)` so `FrameReady` uploads land the instant the worker finishes. `KernelHandle::drop()` bumps `render_epoch` before `Shutdown` so the worker aborts and exits cleanly on window close.

## [v0.4.5] - 2026-11-16

### Added

- **Milestone 17 Part 1 — Nuke Pin Geometry & Viewer A/B Pinning (`tanova-ui`, `tanova-app`):**
  - Exported `PortSide` (`Top`, `Left`, `Right`) and `input_port_side()` from `tanova-ui` so the canvas can place `B` on top, `A` on the left, and the mask on the right.
  - Side-aware input pin anchors, stems, and labels: `Merge2` renders `B` at `rect.center_top()`, `A` at `rect.left_center()`, and `M` at `rect.right_center()`; two-input filters such as `Grade` keep `in` on top and their mask on the right.
  - Side-aware cubic Bezier wire tangents and arrowheads, so wires enter left/right mask pins horizontally instead of from above. Input port hit-testing now uses the same side-aware pin positions.
  - `NodeCanvasState::viewer_slots: [Option<NodeId>; 2]` and `active_viewer_slot` for Nuke-style `1` / `2` viewer input pinning, including deletion pruning and first-frame seeding from the current viewer binding.
  - `NodeCanvasState::select_viewer_slot()` with an A/B comparison guard: pressing the other slot's key while a node stays selected flips the viewer back without overwriting the bookmarked slot.
  - `1` / `2` shortcuts wired in `TanovaApp::handle_shortcuts` and the standalone canvas, with `VIEWER 1` / `VIEWER 2` badges on the active viewer card and a `1/2: view` canvas hint.
- **Milestone 17 Part 2 — Single-Key Node Spawning & Vertical Auto-Chaining (`tanova-ui`, `tanova-app`):**
  - Default Nuke single-key node spawning: `R` Read, `W` Write, `C` Constant, `G` Grade, `B` Blur, `T` Transform, and `M` Merge2. Keys use strict `Modifiers::NONE` so `Ctrl+C` / `Ctrl+V` / `Ctrl+D` keep their clipboard meanings.
  - Spawn guards require the pointer over the canvas with no floating layer capturing it, no focused text/widget keyboard input, no Tab search, no active wire drag, and no open modal. Canvas shortcut messages are dropped while a modal is open.
  - Automatic vertical B-pipe chaining: spawning a processor or combiner with a node selected emits an atomic `UndoableCommand::Batch` of `AddNode` + `ConnectEdge` at `y + 90.0`, nudging `x += 140.0` when branching, and advances selection so `G` -> `B` -> `T` builds a wired column in one undo step.
  - `GraphMirror` command application is idempotent: repeated `AddNode` events update `kind` / `x` / `y` in place while preserving knobs and project-format stamping, and `ConnectEdge` replaces the existing incoming edge on `(to_node, to_port)` instead of duplicating it.
  - `Tab` quick-search and context-menu spawns now share the `spawn_node_message` helper, and the canvas hint reads `R/W/C/G/B/T/M: add node | Tab: search | 1/2: view | D: bypass | F: frame`.
- **Milestone 18 Part 1 — Studio Theme Engine & Node Category Colors (`tanova-ui`, `tanova-app`):**
  - New `tanova-ui::theme` module with `StudioTheme` (`Classic`, `Slate`, `Midnight`), `NodeCategory` (`Io`, `Color`, `Merge`, `Filter`, `Transform`, `Viewer`, `Other`), `ThemePalette`, `node_category()`, `palette()`, and cache-safe `apply_theme_visuals()`.
  - Two-tone node cards: category-colored header band with top-only rounding, dark crimson crashed fill, dimmed disabled state, drop shadow, and `card_corner_radius` per theme (`2` Classic, `3` Slate, `7` Midnight).
  - Themed canvas background and grid: line grid for Classic/Slate, dot grid for Midnight; spacing clamped to `.max(18.0)` at low zoom.
  - Role-colored input pins (`pin_b` / `pin_a` / `pin_m` by `PortSide`) and matching wire colors (`wire_default` for top/B, `pin_a` for left/A, `pin_m` for right/mask).
  - `NodeCanvasState.theme` persists across `execute_new_script()` / script reloads.
  - Top-bar segmented theme selector: `Theme: [Classic] [Slate] [Midnight]`.

- **Milestone 18 Part 2 — Brand-Free Theme Naming, Visual Fixes & Two-Column Inspector (`tanova-ui`, `tanova-app`):**
  - Renamed `StudioTheme` variants to brand-free names: `Classic` (Nuke muscle memory), `Slate` (Natron-inspired), `Midnight` (Fusion-inspired).
  - Distinct visual silhouettes: `Classic` uses full-body category-fill cards with a warm grid; `Slate` uses two-tone header cards on a cool high-contrast grid; `Midnight` uses rounded capsule cards on a deep gunmetal dot grid.
  - Port label wire-clearance fix: `B`/`in` labels shift left of the vertical stem; `A` and `M` labels sit below their horizontal stems so incoming wires no longer slice through them.
  - Theme-coordinated active viewer ring and `VIEWER 1`/`2` badge using `viewer_badge_accent` per theme.
  - Two-Column `PropertiesPanel` Inspector: category header banner with bypass toggle, aligned `egui::Grid` with labeled columns for all knob types (Float, Int, Bool, Text, ComboBox, Color, Vec2).
  - Top-bar labels updated: `Viewer Mode: [Viewer Node] [Direct Target]`, `Theme: [Classic] [Slate] [Midnight]`.
  - Added tests: `classic_slate_and_midnight_palettes_have_distinct_card_and_grid_styles` and `properties_panel_renders_two_column_grid_and_bypass_toggle_across_themes`.

- **Milestone 19 — Graph Organization Cartridges & Canvas Containers (`tanova-nodes`, `tanova-parse`, `tanova-ui`, `tanova-app`):**
  - New `"Dot"` cartridge: a 1-in/1-out routing elbow whose `evaluate()` is a zero-copy passthrough of `PortId(0)`, with an empty `label` knob.
  - New `"BackdropNode"` cartridge: a 0-input canvas container with `label`, `color` (`slate`/`blue`/`teal`/`amber`/`purple`/`crimson`/`green`), `bdwidth` (default `320`), and `bdheight` (default `200`) knobs; its `evaluate()` returns an empty packet.
  - `.nk` / `.tnv` parser normalizes Nuke's plain `Backdrop` to `BackdropNode` and never pops an input from, nor pushes the backdrop onto, the TCL stack, so a saved backdrop can never corrupt downstream wiring on reload.
  - Canvas geometry helpers `DOT_SIZE` (`22x22`), `NODE_SIZE`, `is_dot_node()`, `is_backdrop_node()`, and `node_world_size()`; screen rects, wire endpoints, framing, and box selection all honor the per-node size.
  - `.` single-key shortcut spawns a `Dot`; `Dot` and `BackdropNode` also appear in the `Tab` search, right-click `Add node` menu, and canvas hint (`R/W/C/G/B/T/M/.: add node`).
  - Center-aligned vertical auto-chaining keeps `22px` Dots and `168px` cards on one dead-straight spine, and preserves the historical `90px` pitch for standard cards.
  - `BackdropNode` spawning wraps the current selection in one atomic `Batch` (`AddNode` + `bdwidth`/`bdheight` `SetKnob`s) with `36px`/`44px` padding, and falls back to a default `320x200` backdrop at the cursor when nothing is selected.
  - Three-layer z-order (`Backdrops` -> `Wires` -> `Nodes & Dots`): tinted semi-transparent backdrop bodies, a solid category-colored header bar with the label, and a diagonal bottom-right resize grip.
  - Backdrop header group-drag moves every enclosed non-backdrop node in one coalesced undo step; corner resize commits a single `Batch` of two `SetKnob`s so `Ctrl+Z` restores the previous size in one press. Non-backdrop nodes and ports are hit-tested first, so a card inside a backdrop stays clickable.
  - `PropertiesPanel` renders a `color` preset `ComboBox` for `BackdropNode` and hides the `[Bypass (D)]` toggle for `Dot` and `BackdropNode`.
  - Added tests: `dot_node_spawns_via_period_key_centers_on_spine_and_passes_packet_through`, `backdrop_wraps_selected_nodes_moves_enclosed_nodes_and_round_trips_tcl`, and `backdrop_between_wired_nodes_never_corrupts_the_stack`.

### Fixed

- **Milestone 19 live-GUI interaction fixes (`tanova-ui`, `tanova-app`):**
  - `Dot` grew to `22x22` and its circular body is now a drag handle: a pointer-down inside the body moves the node, and only the top/bottom stem tips can start a wire drag, so a body click can no longer spawn a stray wire.
  - Spawning `.` (`Dot`) or `B` (`Blur`) below an already-wired node now performs a true pipe splice (`up -> new -> downstream`) in one atomic `Batch` and pushes the downstream column down, instead of leaving a dangling wire or nudging the new node sideways.
  - `BackdropNode` spawning wraps the selection with `36px`/`44px` padding and never receives the `x += 140` overlap nudge; right-click and `Tab` spawns preserve the current selection.
- Fixed the live-GUI bug where `BackdropNode` spawned at the cursor instead of wrapping box-selected nodes: all four spawn paths (`Tab` search Enter + mouse-click row, right-click context menu, `+ Add Node` top-bar dropdown, single-key shortcuts) now route through `spawn_node_message`; `TabSearchState` captures `selected_snapshot` / `primary_snapshot` when Tab opens and restores them unconditionally before every popup spawn; canvas pointer press/box-selection/deselect is fully disabled while any spawn UI (Tab popup, context menu, node menu) is open, so a popup click can never wipe `selected_nodes`; right-click on empty canvas never clears the selection; `Shift+B` and plain `Z` spawn `BackdropNode` alongside the existing `R/W/C/G/B/T/M/./Z` keys; `spawn_node_message` Case 0 computes the backdrop bounds from `GraphMirror` world coordinates (`x = min_x - 36`, `y = min_y - 44`, `bdwidth = ((max_x - min_x) + 72).max(200)`, `bdheight = ((max_y - min_y) + 76).max(140)`) using `mirror.node()` directly and keeping all non-backdrop nodes including `Dot` and `Viewer`; `GraphMirror::apply_command` `SetKnob` uses `.insert` so `bdwidth`/`bdheight` are stored even when the `BackdropNode` cartridge isn't linked, and `Batch` applies recursively.
- Added `+ Add Node` top-bar toolbar dropdown (`ui.menu_button`) routing through `spawn_node_message` using `tanova_ui::canvas::spawnable_kinds`.
- Added multi-frame regression tests `tab_search_enter_wraps_box_selected_nodes_in_backdrop_not_at_cursor` and `tab_search_mouse_click_on_backdrop_row_wraps_selected_nodes_without_clearing_selection` driving `TanovaApp::draw` / `NodeCanvas::show` frames (not isolated `spawn_node_message` calls) to catch frame-order selection loss.
  - Backdrop group drag captures its enclosed nodes exactly once at mouse-down, so sweeping an empty backdrop across other cards can no longer capture or pile them together; box selection stays off during node drags and backdrop resizes.
  - Added tests: `dot_body_drag_moves_dot_without_starting_wire_drag`, `spawning_dot_and_blur_on_wired_constant_splices_pipe_and_pushes_downstream_grade`, and `dragging_empty_backdrop_across_nodes_never_captures_or_moves_them`.

### Changed

- Canvas bottom hint now uses printable ASCII separators instead of Unicode bullets, keeping the Linux `egui` glyph atlas clean.

### Known Limitations (Phase 4 carryover)

- **Duplicate / paste use a fixed canvas offset:** `Ctrl+D` duplicate and each `Ctrl+V` paste cascade shift every pasted node by a hard-coded `(40, 40)` offset (`paste_tcl_snippet` adds `offset.0`/`offset.1` to every node's `x`/`y`). There is no way to paste at the cursor, configure the cascade offset or direction, or disable cascading, so repeated pastes always march down-right at a fixed 40pt pitch.
- **No auto-save or crash recovery:** The Milestone 14 unsaved-changes guard prompts on close, but there is no periodic auto-save. A crash or kill loses all work since the last manual `Save`/`Save As`.
- **Sequence render has no resume / checkpoint:** The Milestone 16 `Write` sequence render reports `WriteFrameRendered` (`frame of first..last`) and `WriteCompleted`, but if a render is interrupted there is no checkpoint; re-running always restarts from frame `first` of `first..=last`.
- **File browser filters to supported extensions only:** Milestone 14/16 file dialogs only surface `.tnv`, `.nk`, and `.exr` files (via `is_supported_script_file` / `is_supported_exr_file`). There is no "all files" mode and no recently-opened scripts list.

## [v0.4.0-studio-pipeline] - 2026-11-14

### Added

- **Milestone 14 — Project File Lifecycle, `.tnv` Format & Unsaved-Changes Guard:**
  - Top-bar `File` menu (`New Script`, `Open Script...`, `Save`, `Save As...`, `Quit`) and global shortcuts (`Ctrl+N`, `Ctrl+O`, `Ctrl+S`, `Ctrl+Shift+S`, `Ctrl+Q`).
  - Native `.tnv` project file extension (`Untitled.tnv`) with version-safe extension normalization (`ensure_script_extension`, preserving version dots such as `shot_010.v02.tnv`) alongside full `.nk` Nuke script compatibility (`is_supported_script_file`).
  - Node `(x, y)` coordinate persistence via `xpos` and `ypos` in `Dag::export_to_tcl()` and `tanova-parse` (`ParsedNode.xpos` / `ypos`) without polluting node `KnobTable` sliders.
  - Monotonic `op_id` revision dirty-state tracking on `UndoStack` (`current_op_id`, `mark_saved`, `clear_and_mark_clean`, `is_dirty`) with `KernelMessage::{MarkClean, NewScript, ReplaceDag, SaveScript}` and `KernelEvent::{DirtyStateChanged, ScriptSaved, ScriptError}`.
  - `GraphMirror::clear()`, `GraphMirror::from_dag()`, and `NodeCanvasState::reset_for_script()` for full UI/canvas synchronization on script load and reset.
  - High-contrast top-bar project pill badge (slate `Untitled.tnv` when clean, amber `Untitled.tnv *` when dirty) with hover tooltip displaying full path and `epoch`.
  - In-app `FileModalState` (`Open`, `SaveAs`) with directory navigation, `[Paste]` filename button, and `arboard` cross-platform clipboard bridge (`bridge_clipboard_paste`).
  - `PendingUnsavedAction` state machine and `"Unsaved Changes"` confirmation dialog (`Save`, `Discard Changes`, `Cancel`) intercepting OS window close requests (`ViewportCommand::CancelClose`).
  - Added Section 8 to `ARCHITECTURE.md` documenting zero-copy GPU residency (`TileStorage::GpuResident`), demand-driven temporal input hooks, and Blackboard state sharing.
- **Milestone 15 — Node Bypass (`D`), Sub-Graph TCL Clipboard & Canvas Framing:**
  - Node bypass state (`disabled: bool`) across `DagNode`, `NodeSnapshot`, `CanvasNode`, and `RemoveNode`/`RestoreNode` with `UndoableCommand::SetDisabled { node, disabled }`, `OpHash` differentiation, and zero-copy `PortId(0)` passthrough in `Dag::pull`.
  - `.tnv` / `.nk` persistence for `disable true` in `Dag::export_to_tcl()` and `tanova-parse`.
  - Nuke-style dimmed node card and diagonal red `X` overlay on bypassed nodes, plain `D` shortcut (supporting multi-node `Batch` undo), and `"Toggle Bypass (D)"` context menu item.
  - Canvas `F` shortcut (`NodeCanvasState::frame_nodes`) to center and fit selected or all nodes in the viewport (`zoom` clamped to `0.25..=1.5`).
  - Sub-graph TCL clipboard serialization (`export_selection_to_tcl`) and remapped atomic paste (`paste_tcl_snippet`) supporting `Ctrl+C` (Copy), cascading `(+40, +40)` `Ctrl+V` (Paste), and `Ctrl+D` (Duplicate without modifying clipboard) in a single `UndoableCommand::Batch` undo step.
- **Milestone 16 — Multi-Channel OpenEXR `Write`, Sequence Renderer & EXR Browser:**
  - 32-bit float OpenEXR file exporter (`tanova_io::write_exr_to_path`) with symmetric Bottom-Left to Top-Left Y-inversion, automatic parent directory creation (`create_dir_all`), and `"rgba"` / `"all"` multi-channel AOV export (`DepthZ` and custom layers sorted lexically).
  - `"Write"` cartridge (`tanova-nodes`) operating as a zero-copy interactive passthrough during viewport scrubbing and exporting frame sequences via `export_packet_with_write_knobs`.
  - Decoupled `FrameExporter` callback in `EvalContext` and `KernelMessage::ExecuteWriteNode` sequence render loop (`first..=last`) with per-frame cache clearing, playhead `Time` restoration, and non-dirtying execution.
  - `"Write"` node `channels` dropdown (`rgba` / `all`), `[Render Sequence to Disk]` button (`pending_write_render`), and pure-ASCII render progress/completion status in the top bar (`WriteFrameRendered`, `WriteCompleted`).
  - Headless `--out-exr <path>` CLI render flag in `tanova-cli`.
  - Nuke/Natron-style `Browse...` button (`FileBrowseRequest`) beside `"file"` knobs on `"Read"` and `"Write"` nodes opening `BrowseReadExr` / `BrowseWriteExr` modals with `[EXR]` file filtering, inline `+ Create Folder` directory creation, and automatic frame-sequence detection (`detect_exr_sequence_in_dir`).

### Changed

- Replaced flat 16 ms worker thread sleep in `kernel_loop` (`tanova-kernel/src/bus.rs`) with an adaptive 2–16 ms GPU yield scaled by render duration.

### Fixed

- **Modal Close State Machine:** Fixed `draw_file_modal` bug where `self.file_modal` remained open after clicking `Save`, `Open`, `Cancel`, or pressing `Escape` by taking ownership via `self.file_modal.take()` and resolving an explicit `ModalOutcome`.
- **Linux Missing-Glyph Tofu Boxes:** Replaced Unicode symbols (`●`, `📁`, `📄`) with 100% printable ASCII (`Untitled.tnv *`, `[..] Parent Directory`, `[DIR]`, `[TNV]`, `[NK]`, `[EXR]`, `->`) and hidden dot-folder filtering (`.git`).
- **Modal Centering & Single-Paste Replacement:** Anchored `FileModalState` and `Unsaved Changes` dialogs to `Align2::CENTER_CENTER`, and added auto-focus + full-text selection (`CCursorRange`) on `file_input` upon modal open so `Ctrl+V` replaces `"Untitled.tnv"` cleanly without double-pasting.
- **Linux X11/Wayland Canvas Copy/Paste:** Fixed `Ctrl+C` and `Ctrl+V` on the Node Canvas by retaining a persistent `arboard::Clipboard` instance on `TanovaApp` (preventing Linux clipboard drop on scope exit), adding `internal_clipboard` fallback, and handling both `egui::Event::Copy`/`Paste` and `Key::C`/`Key::V`.
- **`Write` Plain Filename Sequence Auto-Numbering:** Fixed `Write` sequence rendering overwriting a single file when given a plain filename without `%04d` or `#` (e.g., `my_shot.exr`) by automatically numbering exported frames as `{base_stem}.{:04}.{ext}` (`my_shot.0001.exr`, `my_shot.0002.exr`, etc.) while keeping the clean filename in the knob.
- **`Read` Browser Frame-Range Synchronization:** Fixed `Read` file browser leaving default `first = 1, last = 100` untouched when selecting single frames or plain filenames by extending `detect_exr_sequence_in_dir` (supporting directories, stem-to-sequence lookup, and single-frame ranges) and updating `"file"`, `"first"`, and `"last"` together in an atomic `UndoableCommand::Batch`.

### Known Limitations (v0.4.0)

- **Cache Eviction:** No automatic LRU cache eviction during interactive scrubbing; long sessions may accumulate memory until the script is reloaded or a sequence render triggers a cache clear. *(Resolved in v0.5.0/v0.6.5 with bounded GreedyDual-Size caching and governor-driven eviction.)*
- **Color Management:** Lacks OpenColorIO (OCIO) integration. OpenEXR files are read, processed, and displayed in the Viewer as raw linear data without display transforms (e.g., sRGB/ACES).
- **Parameter Animation:** No keyframing or Curve Editor. Node knobs (e.g., `Grade` multiply) remain static across the timeline. *(Resolved in v0.5.0/v0.6.0 with keyframes and the Curve Editor.)*
- **Graph Parallelism:** Branch evaluation in `Dag::pull` is currently single-threaded.

## [v0.3.1-ux-hardening] - 2026-11-13

### Added

- Explicit `ViewerWorkflow` toggle (`Nuke Node` vs `Fusion Target`) in the top bar with atomic `RouteNukeViewer` routing.
- Physical `Tab` quick-search popup on the Node Canvas (intercepting `egui` focus cycling via rising-edge `key_down` + `consume_key`).
- Bidirectional wire dragging (`FromOutput`, `FromInput`, `Detaching` rip-off) with `Escape` / right-click zero-side-effect cancellation.
- World-space box selection, Shift multi-selection, and multi-node group dragging.
- Nuke-style interactive red/green X/Y Transform handle in `ViewerPanel` with axis constraints (`X`, `Y`, free 2D) and in-flight drag accumulation.
- Global `Ctrl+Z` (Undo) and `Ctrl+Shift+Z` / `Ctrl+Y` (Redo) keyboard shortcuts with focus guards.
- Transactional `UndoableCommand::Batch` with step-by-step enrichment and automatic all-or-nothing rollback on cycle detection.
- Time-bounded (400 ms) gesture coalescing on `UndoStack` for `SetKnob`, `MoveNode`, and group `Batch` moves.
- `ProjectFormat` top-down propagation in `EvalContext` and automatic stamping onto newly spawned `Constant` nodes.

### Fixed

- Unconnected `Viewer` node and empty-packet viewport clearing (`frame --`).
- Node card port label collisions (`B`, `A`, `M` vs `in`, `M` positioned above stem tips).
- `Transform` + `Merge2` format canvas alignment and transparent out-of-bounds sampling.
- Downstream-only DAG cache invalidation (`invalidate_downstream`) on `SetKnob` and warm pixel cache preservation on layout-only `MoveNode`.
- Optimistic `GraphMirror` updates and `awaiting_kernel` repaint wakeups eliminating drag and undo visual lag.

## [v0.3.0-studio-io]

### Added

- **Milestone 11:** Spatial `Blur` cartridge with dynamic `BBox` expansion, `extract_padded_tile` aprons, WGSL storage buffers (`var<storage, read>`), and zero-radius `Arc` bypass.
- **Milestone 12:** `Mat3x3` 2D affine matrix engine, inverse bilinear sampling (`transform.wgsl` + CPU fallback), and interactive viewer overlay foundation.
- **Milestone 13:** Safe OpenEXR reader (`exrs`) with `f16` conversion, Top-Left to Bottom-Left Y-inversion, `displayWindow`/`dataWindow` intersection, single-worker 32-frame LRU `DiskCache` with thundering-herd suppression, `Read` cartridge (`%04d`/`####` sequence expansion, `error`/`black`/`nearest` missing-frame policies), and persistent timeline playback UI.

### Fixed

- Integrated GPU queue starvation via background worker thread frame yielding.
- `egui` 0.37 resizable panel infinite growth feedback loop (`TIMELINE_HEIGHT + item_spacing.y` reservation).

## [v0.2.0-render-core]

### Added

- **Milestone 7:** Nuke Bottom-Left `(0,0)` spatial coordinate system (`div_euclid`/`rem_euclid`), `BBox`, `Format`, `EdgeMode`, governed planar `TileBuffer` (`Uniform` 4-byte fast-path + `Dense` with `MemoryPermit`), and tile apron stitcher.
- **Milestone 8:** Cached `GpuComputeEngine` (`wgpu`) with 16-byte aligned WGSL shaders, exact Nuke `Grade` (with `unpremult` and `NaN`-safe inverse gamma) and `Merge2` (`over`, `under`, `plus`, `from`, `minus`, `multiply`, `stencil`, `mask` with B-pipe AOV preservation), and `Constant` cartridge.
- **Milestone 9:** Asynchronous background render loop with queue draining, live `ViewerPanel` (`NEAREST` texture upload, gain/gamma display transform, Bottom-Left float RGBA sampler HUD), and auto-generated `PropertiesPanel`.
- **Milestone 10:** `.nk` TCL stack-machine parser (`set`, `push`, `push 0`, `inputs N+M`, `addUserKnob`), `PassthroughNode` for unknown Foundry classes, `Dag::export_to_tcl()`, TCL math/expression evaluator (`expr_tcl.rs`), and headless `tanova-cli` executable.

## [v0.1.0-chassis]

### Added

- **Milestones 1–6:** 8-crate Cargo workspace, `Packet` and `EvalContext` `TypeMap` blackboards, MPSC `KernelBus` & `UndoStack`, `MemoryGovernor` & `catch_unwind` panic airbag, Lazy-Pull `Dag` with cycle detection and `blake3` `OpHash` caching, compile-time `inventory` cartridge registry, and custom Top-to-Bottom `egui::Painter` Nuke node canvas.
