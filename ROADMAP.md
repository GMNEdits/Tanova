# TANOVA ROADMAP - PHASE 1: THE IMMORTAL CHASSIS
*AI DIRECTIVE: Execute one milestone at a time. Do not skip or combine milestones.*

**Milestone 1: Workspace Initialization**
Generate the root `Cargo.toml` workspace defining 8 crates: `tanova-kernel`, `tanova-nodes`, `tanova-ui`, `tanova-render`, `tanova-parse`, `tanova-io`, `tanova-cli`, and `tanova-app`. Initialize all as empty crates.

**Milestone 2: Hardware & Blackboard Types (tanova-kernel & tanova-app)**
Initialize the shared `Arc<wgpu::Device>` in `tanova-app`. In `tanova-kernel`, implement `Packet` and `EvalContext` using a type-map pattern (`anymap`), and define the `NodeTrait` with `evaluate` and `serialize_to_tcl`.

**Milestone 3: The Message Bus, Threading & Governor (tanova-kernel)**
Implement the MPSC command channel and the Render-to-UI texture channel. Set up the Microkernel to run on a background thread. Implement the `evaluate_with_airbag` panic-catching function.

**Milestone 4: The DAG Topology & Cache Hashing (tanova-kernel)**
Implement the DAG using a Lazy Pull architecture. It tracks generic NodeIds and edges. Add the `blake3` OpHash generation and a basic RAM Cache map.

**Milestone 5: The First Cartridge (tanova-nodes)**
Create `dummy.rs`. Implement `NodeTrait`, `serialize_to_tcl`, and use the `inventory` crate to self-register it into a global node registry.

**Milestone 6: The Custom Nuke Canvas (tanova-ui)**
Create a custom `egui::Painter` widget drawing two rectangles with a Top-to-Bottom directional arrow connection. Wire it to `tanova-app` so it sends commands to the background kernel and safely reads off-screen `wgpu::TextureView`s.

# TANOVA ROADMAP - PHASE 2: THE RENDER CORE
*AI DIRECTIVE: Execute one milestone at a time. Do not skip or combine milestones.*

**Milestone 7: Nuke Spatial Types, Governed Planar Tiles & Apron Stitching (`tanova-kernel` & `tanova-render`)**
Inject the shared `MemoryGovernor` into `EvalContext` so cartridges can reserve bytes during evaluation. In `tanova-render`, implement Bottom-Left `(0,0)` spatial types (`TileCoord`, `TileRange`, `BBox`, `Format`, `RegionOfInterest`, `EdgeMode`) with Euclidean negative-coordinate tile math; a governed `TileBuffer` with collapsed uniform and dense representations; `ChannelPlane` / `Raster2D` planes with zero-copy channel pass-through and the canonical Bottom-Left to Top-Left `RGBA8` display conversion; and `extract_padded_tile` apron stitching that samples neighbouring tiles without grid seams.

**Milestone 8: GPU Compute Shader Engine & Core VFX Cartridges (`Constant`, `Grade`, `Merge2`)**
Align sparse input ports so port indices always match the Nuke `B` / `A` / `mask` order. Build a cached `wgpu` compute engine that compiles `Grade` and `Merge2` pipelines once, injects it through `EvalContext`, and runs 16-byte-aligned WGSL kernels over dense tiles with an identical CPU fallback and a zero-allocation uniform-tile fast path. Implement the three core cartridges (`Constant`, `Grade`, `Merge2`) with exact Nuke math, AOV preservation, and self-registration.

**Milestone 9: The Live Nuke Viewer, Off-Screen Texture Bridge & Properties Bin (`tanova-ui` & `tanova-app`)**
Stream `Arc<wgpu::TextureView>` frames from the kernel thread to an egui viewer panel without CPU copies, and add a properties bin that edits the selected node's knobs through the message bus.

**Milestone 10: The `.nk` TCL Stack-Machine Parser & Headless Render CLI (`tanova-parse` & `tanova-cli`)**
Implement the `.nk` TCL stack-machine parser, round-trip graph serialization, and a headless `tanova-cli` render path that loads a script, evaluates the DAG, and writes a display-transformed image.

# TANOVA ROADMAP - PHASE 3: THE SPATIAL ENGINE
*AI DIRECTIVE: Execute one milestone at a time. Do not skip or combine milestones.*

**Milestone 11: The Spatial Engine (Gaussian Blur, BBox Expansion & Storage Buffers)**
Add a `blur.wgsl` compute pipeline backed by `var<storage>` pixel buffers so padded apron tiles larger than 3 MB still dispatch, and implement the `Blur` cartridge with BBox expansion, non-RGBA channel pass-through, and a matching CPU fallback.

**Milestone 12: Transform Concatenation (Matrix Math & Filter Sampling) + Interactive Viewer Overlays**
Implement a `Transform` cartridge with 3x3 matrix concatenation and bilinear filter sampling, and add interactive viewer overlays (bounding boxes, handles) driven by the same transform data.

**Milestone 13: Multi-Channel EXR I/O & Timeline Playback (`tanova-io`)**
Read and write multi-channel OpenEXR frames and drive timeline playback through the message bus.

# TANOVA ROADMAP - PHASE 4: APPLICATION LIFECYCLE & STUDIO PIPELINE
*AI DIRECTIVE: Execute one milestone at a time. Do not skip or combine milestones.*

**Milestone 14: Application File Menu & Script Lifecycle (`tanova-app`, `tanova-kernel`, `tanova-parse`, `tanova-ui`)**
Application File Menu (`New`, `Open .nk`, `Save`, `Save As`), `xpos`/`ypos` Layout Persistence, Revision Dirty-State Tracking & Unsaved-Changes Close Guard

**Milestone 15: Node Bypass, Copy/Paste & Duplicate (`tanova-app`, `tanova-kernel`)**
Node Bypass (`D` Key), Copy/Paste (`Ctrl+C`/`Ctrl+V` via `.nk` TCL Clipboard) & Duplicate

**Milestone 16: Multi-Channel EXR `Write` Cartridge & Sequence Render Execution (`tanova-io`, `tanova-app`)**
Multi-Channel EXR `Write` Cartridge & Sequence Render Execution

# TANOVA ROADMAP - PHASE 5: UI/UX POLISH & ARTIST MUSCLE MEMORY
*AI DIRECTIVE: Execute one milestone at a time. Do not skip or combine milestones.*

**Milestone 17: Nuke Pin Geometry, `1`/`2` Viewer Input Pinning, Single-Key Node Spawning & Vertical Auto-Chaining (`tanova-ui` & `tanova-app`)**
Nuke Pin Geometry (`B` Top, `A` Left, `M` Right), `1`/`2` Viewer Input Pinning, Single-Key Node Spawning & Vertical Auto-Chaining

**Milestone 18: Node Category Colors, High-Contrast Dark Theme + Studio Palettes & Two-Column Inspector Grid (`tanova-ui` & `tanova-app`)**
Node Category Colors, High-Contrast Dark Theme + Studio Palettes (`Classic`, `Slate`, `Midnight`) & Two-Column Inspector Grid

**Milestone 19: Graph Organization Cartridges & Canvas Containers (`Dot` Routing Elbows & `Backdrop` Boxes) (`tanova-kernel`, `tanova-parse`, `tanova-ui`, `tanova-app`)**
Graph Organization Cartridges & Canvas Containers (`Dot` Routing Elbows & `Backdrop` Boxes)

# TANOVA ROADMAP - PHASE 6: PRODUCTION COMPOSITING ENGINE

*AI DIRECTIVE: Execute one milestone at a time. Do not skip or combine milestones.*

**Milestone 20: Bounded GreedyDual-Size DAG Cache, Viewer Display Transforms & Channel Soloing**
Bounded GreedyDual-Size DAG cache (cost- & recency-aware eviction), Viewer display transforms (`Linear`, `sRGB`, `Rec.709`, `ACES`) and `R`/`G`/`B`/`A` channel soloing, plus core color/alpha cartridges (`Premult`, `Unpremult`, `ColorCorrect`, `Invert`).

**Milestone 21: Demand-Driven Input & Temporal Routing (`Switch`, `TimeOffset`, `FrameHold`) & Pipe Splicing on Drop**
Nodes that selectively evaluate upstream inputs or shift evaluation time (`Switch`, `TimeOffset`, `FrameHold`), and pipe splicing that reconnects upstream/downstream wires when a node is dropped.

**Milestone 22: Keyframe Animation Engine (`{curve ...}`), Animated Knob Indicators & Timeline Keyframe Ticks**
Per-knob keyframe curves (`{curve ...}` syntax), animated knob value indicators in the properties bin, and keyframe ticks on the timeline playhead.

# TANOVA ROADMAP - PHASE 7: STUDIO COMPOSITING, SPATIAL WARPING & CURVE EDITOR

*AI DIRECTIVE: Execute one milestone at a time. Do not skip or combine milestones.*

**Milestone 23: Interactive Curve Editor tab & Node Graph Minimap** — COMPLETE (v0.6.0)
Interactive curve editor with draggable keyframes and interpolation modes (`tanova-ui`), Node Graph Minimap for navigating large graphs (`tanova-ui`), Projective Homography & Optical Defocus engine (`tanova-render`), and `Mirror` / `Ramp` / `Glow` cartridges (`tanova-nodes`).

**Milestone 24: CornerPin2D & Defocus cartridges + UI integration** — COMPLETE (v0.6.0)
`CornerPin2D` with interactive 4-corner Viewer overlay handles, `Defocus` cartridge, and full UI integration for all Phase 7 nodes.

# TANOVA ROADMAP - PHASE 8: PROJECT FORMAT VERSIONING, ATOMIC SAVE & CRASH RECOVERY
*AI DIRECTIVE: Execute one milestone at a time. Do not skip or combine milestones.*

**Milestone 25: `.tnv` Schema Versioning, Atomic Save, Confirmed Dirty-State Save, Idle Auto-Save & Crash Recovery** — COMPLETE (v0.6.5)
Stamps every exported `.tnv` with `# tanova_schema 1` on line 2 (line 1 stays Nuke's `version 15.0 v5`). Parser validates the header: `v == 0 || v > TANOVA_SCHEMA_VERSION` is rejected; a missing header loads normally (legacy `.tnv` / external `.nk`). Adds `# tanova_recovery_source <path>` metadata parsed into `ParsedScript.recovery_source`. Save becomes atomic: hidden temp file in the same directory, `create_new`, `write_all`, `flush`, `sync_all`, drop, `rename`, best-effort temp removal on failure. A failed `SaveScript` emits `ScriptError` plus `DirtyStateChanged { is_dirty: undo_stack.is_dirty() }` and must NOT call `mark_saved()`. Save is confirmed-only: `execute_save_to_path` no longer clears dirty or binds `script_path`; only `ScriptSaved` does, and follow-up actions (`pending_post_save`) run only after confirmation. `WriteAutoSave` never touches `mark_saved()`, `is_dirty`, or `render_viewer()`. Auto-save gating: idle ≥ 3 s, min interval 30 s, not dragging, no modal/pending recovery, not already saving. `recovery_dir` is `Some(...)` only in live desktop startup; `None` in headless/tests. Recovery restore uses `parsed.recovery_source` for `script_path` (never the hidden `autosave.tnv`) and marks `is_dirty = true`. Centered ASCII "Crash Recovery" modal (Restore / Discard). Clean-exit cleanup via `on_exit` removes any pending snapshot.

**Milestone 26: Real GUI RAM Budget, Cooperative Cache Eviction & 1080p Speed Gate** — COMPLETE (v0.6.5)
Real 1–2 GiB auto-scaled GUI `MemoryGovernor` cap; cooperative `Dag` cache eviction (evicts lowest-priority entry on `MemoryExceeded`, retries once); `DiskCache::clear()` releases `MemoryPermit`s; `PurgeCache` + live top-bar `RAM` meter & `Purge` button; safe `N - 2` `std::thread::scope` tile multi-threading; per-node timing heat bars + non-blocking hover tooltips; `tanova-cli --bench-1080p` speed gate.

**Milestone 27: Full-Res-Safe Viewer Proxy & Remaining Cleanup** — COMPLETE (v0.6.5)
`1:1` / `1:2` / `1:4` Viewer Proxy (`ProxyScale`, `Ctrl+P`, amber `PROXY` badge, full-res logical handles & full-res `Write` lock); direct-slice + parallel `to_top_left_rgba8_with_view`; layout-only `MoveNode` render skip & `Arc<Packet>` upload dedupe; surgical downstream cache invalidation on `AddNode`/`ConnectEdge`/`Batch`; `1920×1080` knob fix across `Constant`/`CheckerBoard2`/`Ramp`/`Reformat`/`Crop`; `CornerPin2D` upstream format inheritance + `[Set to Input]`; top-bar `1280px` fit + bottom-dock export pill; unused `RamCache` removal; `Cargo.toml` repo URL fix; `LICENSE-MIT`/`LICENSE-APACHE`, `deny.toml`, `.github/workflows/ci.yml`; plain-English `README.md` rewrite.

# TANOVA ROADMAP - PHASE 9 (v0.7.0): MASKING, KEYING & ERROR UX
*AI DIRECTIVE: Execute one milestone at a time. Do not skip or combine milestones.*

**Milestone 28: Shared Viewer Overlay Module, `Ramp` Handles & Node Error UX** — COMPLETE (v0.7.0-testing)
A shared, extensible Viewer overlay module (`tanova-ui/src/overlay.rs`) so every 2D handle — `Transform` jack, `CornerPin2D` corners, and new `Ramp` endpoints — lives in one input path. `OverlayViewport` reproduces the Viewer coordinate helpers proxy-safely so all handles write full-resolution logical coordinates even at 1:2/1:4 proxy. `emit_2d_knob_command` preserves the untouched alpha channels (`[x, y, prev[2], prev[3]]`) and auto-keys via `Batch([SetKnob, SetKnobCurve])` when the knob has an active curve. `OverlayState` with `is_dragging()` and `OverlayResponse { consumed_pointer, commands }`; per-kind handlers for `Transform` (exact red X/green Y/crosshair/dashed box/smooth drag), `CornerPin2D` (orange quad + numbered handles clamped to `[-fw..=2*fw, -fh..=2*fh]`, auto-key) and `Ramp` (`p0`/`p1` from effective `KnobValue::Color`, `Color32::from_rgb(100,200,255)` line 1.5px, 7.0px `"P0"`/`"P1"` handles highlighted on hover/drag, full-res logical coords, suppress pan, `request_repaint`). `ViewerPanel::show` signature and `is_dragging_overlay()` stay 100% backward-compatible; the overlay runs strictly before pan/drag handling. Exact-origin node error reporting: `NodeErrorInfo { node, message, crashed }` and `KernelEvent::NodeErrors(Vec<NodeErrorInfo>)` emitted on every `render_viewer()` pass (empty vec clears), reporting the failing origin node (e.g. `Read #4` → `NodeId(4)`, never the Viewer `NodeId(3)`). `GraphMirror::node_errors` updated on `NodeErrors`, pruned on `RemoveNode`, cleared on `clear()`/`NewScript`/`ReplaceDag`; canvas draws a 2.0px `Color32::from_rgb(235,75,70)` border plus `"CRASH"`/`"ERR"` pill, and the `Order::Tooltip` hover area shows the truncated error reason. `ViewerPanel::active_error` paints a non-blocking dark-red banner pinned to the top interior edge of the Viewer viewport.

**Milestone 29: Extensible Node Data Model & Interactive `Roto`**
Extensible per-node data model; interactive `Roto` shape drawing with Viewer overlay handles.

**Milestone 30: `ChromaKey`**
`ChromaKey` cartridge with screen color selection, spill suppression, and Viewer integration.

## Release & Tagging Policy

- Every milestone/version tag must first record all Added, Changed, and Fixed items in `CHANGELOG.md`.
- Every release must use an annotated Git tag (`git tag -a vX.Y.Z-... -m "..."`) and push both the branch and `--tags` to `origin`.

## Release History

- **[v0.8.7] - 2026-12-19:** Live expressions, daily FX nodes, vector Text, Merge2 AOV routing, Viewer Scopes, and Viewer AOV layer selector (Milestones 47-52). See `CHANGELOG.md`.
- **[v0.8.6] - 2026-12-16:** Windows Light Mode theme pinning, `Read` sequence and recovery hardening, and standalone `Roto` mask bounds. See `CHANGELOG.md`.
- **[v0.8.5] - 2026-12-13:** Phase 13 stability, 4K hardening, daily I/O, and core workspace (Milestones 41–46B). See `CHANGELOG.md`.
- **[v0.8.0] - 2026-12-08:** Phase 12 core completeness, stability, 1080p performance, and artist tooling (Milestones 37–40). See `CHANGELOG.md`.

- **[v0.6.0] - 2026-11-22:** Phase 7 Studio Compositing, Spatial Warping & Curve Editor (Milestones 23–24). See `CHANGELOG.md`.
- **[v0.5.0] - 2026-11-19:** Phase 6 Production Compositing Engine (Milestones 20–22).


# TANOVA ROADMAP - PHASE 11 (v0.7.5): STUDIO WORKSPACE, PLAYBACK CACHE, CURVES & COLOR

- **Milestone 32 - Studio File & Workspace UX:** Project-relative media paths, Recent Projects, a "Show all files" browser toggle, and smart duplicate/paste placement.
- **Milestone 33 - Viewer Playback & Render Efficiency:** Bounded Viewer playback RAM cache with a green timeline bar, top-down ROI culling, and small-format `Blur`/`Defocus` border-tile optimization.
- **Milestone 34 - Curve Editor Depth:** Draggable Bezier tangents, `{curve ...}` slope serialization, and multi-key box selection.
- **Milestone 35 - Pure-Rust Color Pipeline:** Linear, sRGB, Rec.709, and camera log on `Read`, `Viewer`, and `Write`, plus a 1D/3D `.cube` `LUT` cartridge.

# Phase 12 (v0.8.0): Core Completeness, Stability, 1080p Performance & Artist Tooling Depth

**Complete (Milestones 37–40).**

- [x] **Milestone 37 (Core correctness).** Shipped 28 Merge2 operations, five spatial filters, CLI and desktop EXR color and channel parity, tetrahedral 3D LUT interpolation, and HDR regressions.
- [x] **Milestone 38 (Stability).** Added worker panic isolation, serialized GPU tests, 4K multi-layer EXR stress coverage, and round trips for all 32 artist-facing nodes.
- [x] **Milestone 39 (1080p performance).** Accelerated Blur, Glow, and CornerPin2D, added reusable GPU scratch and Viewer upload buffers, and recorded baseline deltas in the 1080p benchmark.
- [x] **Milestone 40 (Artist tooling).** Shipped Roto holes and motion blur, Viewer pixel and ROI overlays, shortcut isolation, ChromaKey calibration, and golden `.nk` tests.

Release polish adds FPS-paced playback, clickable reference curves, undoable backdrop expansion, Save As media rebasing, external LUT invalidation, and EXR resume validation.

# Phase 13 (v0.8.5): Stability, 4K Hardening, Daily I/O & Core Workspace

**Complete (Milestones 41–46 and 46B).**

- [x] **Milestone 41 (Stability and 4K hardening).** Shipped a byte-budgeted EXR frame cache with cooperative eviction, transient failure recovery, Read/CubeLUT Reload, and atomic Windows saves.
- [x] **Milestone 42 (EXR fidelity).** Shipped multi-part EXR input and overscan preservation.
- [x] **Milestone 43 (Daily I/O).** Shipped PNG, JPEG, and TIFF still I/O, plus EXR half-float and ZIP/PIZ/DWAA export controls.
- [x] **Milestone 44 (Core workspace).** Shipped Project Settings (`S`), persisted in `Root`, Node Rename (`N`), and Viewer A/B Wipe (`W`).
- [x] **Milestone 45 (Daily workspace depth).** Shipped `PlaybackRamCache` byte budgeting, Windows disk-space preflight, `Auto-Align (L)`, `StickyNote` and `NoOp`, and the `perf_parity` debug speedup.
- [x] **Milestone 46 (Dual Viewers and Properties overhaul).** Shipped dual side-by-side Viewer panes (`Viewer 1 | Viewer 2`) with independent channels, zoom/pan, and active slot bindings, plus the Milestone 46B full-height collapsible Properties rail, persistent `WorkspacePreferences`, `Stack` / `Focus` styles, 1-row icon headers, and responsive knob layout.

**Release status:** All verification gates pass and live GUI sign-off is complete; `v0.8.5` and `v0.8.6` shipped, and `v0.8.7` adds live TCL expressions, linked node cloning, daily FX nodes, vector Text, Merge2 `also_merge` AOV routing, Viewer Scopes, and the Viewer AOV layer selector (Milestones 47-52).

**Milestone 47 (released in `v0.8.7`): Configurable Roto & Masking Workflows, Feather Range & Inverted Matte Bounds.** Added `RotoWorkflowPreset` (`Follow Theme` / `Merge Branch` / `Direct Mask Pin`) in `WorkspacePreferences`, `M` mask ports on `ColorCorrect` and `Invert`, `Roto` `cutout` output and `combine` modes, `feather` range aligned to `0.0..=64.0`, inverted standalone `Roto` mask bounds, and extreme-HDR overflow hardening. Workspace UI naming stays trademark-free (`Stack` / `Focus`, `Merge Branch` / `Direct Mask Pin`). See `CHANGELOG.md` and `V1_BUCKET.md` Milestone 47.

**Milestone 48 (released in `v0.8.7`): Script, Clipboard & Recovery Integrity Hardening.** Hardened full-state clipboard capture, transactional project open, confirmed autosave state with failure backoff, parser diagnostics and nesting limits, dry-run script validation, and cross-OS foreign path protection. See `CHANGELOG.md` and `V1_BUCKET.md` Milestone 48.

**Milestone 49 (released in `v0.8.7`): Live Per-Frame Expressions, Linked Node Cloning & Save Overwrite Protection.** Added the kernel-side pure TCL expression evaluator (`sin`, `cos`, `tan`, `abs`, `floor`, `ceil`, `round`, `sqrt`, `min`, `max`, `pow`, `clamp`, `lerp`, `[frame]`, `[value Node.knob]`, `[getenv VAR]`), Properties inline `=` expression editing with live node errors and `.tnv` / `.nk` double-braced round-trip, linked node cloning (`Alt+K`) with synchronized parameters, `Unlink` value freeze, `tanova_clone` serialization, and clipboard round-trip, plus the Save / Save As `"Replace Existing File?"` overwrite guard and directory validation. See `CHANGELOG.md` and `V1_BUCKET.md` Milestone 49.

**Milestone 50 (released in `v0.8.7`): Daily FX Nodes (Noise, Grain, HueShift, STMap) & Categorized Spawn Menus.** Added deterministic SplitMix64 3D `Noise` (`fbm`/`turbulence`/`cellular`, per-row lattice precompute, uniform-color collapse), zero-mean film/sensor `Grain` (trademark-free presets, luminance zone controls, alpha gating, AOV preservation), HDR-safe `HueShift` (global/selective modes, unpremult, mask), and UV-warping `STMap` (3-port, all 5 filters, 4 edge modes, cached `SrcSampler` tile lookups). Categorized category-grouped spawn submenus (`I/O`, `Color`, `Merge`, `Filter`, `Transform`, `Viewer`, `Keyer`, `Util`, `All`) for canvas right-click `"Add node"` and top `"+ Add Node"` toolbar. Direct per-tile `TileBuffer` reads replace per-pixel `HashMap` lookups across all four cartridges; bit-for-bit pixel parity preserved. See `CHANGELOG.md` and `V1_BUCKET.md` Milestone 50.

**Milestone 51 (released in `v0.8.7`): Text Vector Typography, Font Browser & Merge2 AOV Routing.** Added `ab_glyph` TrueType/OpenType rendering to `Text` with `sans`/`serif`/`mono`/`bitmap` font presets, project-relative `font_file`, bounded 16-entry parsed-font cache with mtime/size cache salt, `InvalidKnob` reporting for invalid fonts, and preserved crisp 5x7 bitmap output for deterministic golden tests. Added Text `font`/`anchor`/`align`/`output` dropdowns, inspector float ranges and tab placement, second-row `font_file` `Browse...` layout, and an in-app `TrueType / OpenType font` browser with filtering, validation, relative paths, and undoable updates. Added `Merge2` `also_merge` AOV routing (`none`/`all`/comma-list, exact names, layer prefixes, `depth` aliases, zero-copy disjoint pass-through, shared-plane operation/mask/mix handling, and `.nk` round-trip). See `CHANGELOG.md` and `V1_BUCKET.md` Milestone 51.

**Milestone 52 (released in `v0.8.7`): Viewer Scopes & Viewer AOV Layer Selector.** Added the pure Viewer Scopes engine (`tanova-render/src/scopes.rs`) with stride-capped sampling (`<= 262,144` samples/frame), O(1) uniform-tile fast paths for Histogram (256-bin RGB + Luma, linear/log), Waveform (`256x128` Luma IRE), RGB Parade (`258x128` R/G/B zones), and Vectorscope (`256x256` Rec.709 Cb/Cr with neutral-center-excluded normalization, luminous hue reconstruction, and exact `R/Y/G/C/B/M` target projection), clipping and mean luma readouts. Added the zero-idle-cost resizable `ScopesPanel` left dock (`tanova-ui/src/scope.rs`) toggled from the top toolbar (`Scopes` next to `Props`), closed by default, keyed by `(frame_epoch, raster_ptr, effective_layer, settings)` for zero work on idle repaints, reusing `TextureHandle::set` on matching dimensions, releasing all GPU textures and CPU buffers on close, with `View LUT` sync or manual `Linear`/`sRGB`/`Rec.709` transfer, `Log` histogram, and trace `Gain` (`0.25..=4.0`). Added the automatic Viewer AOV layer selector (`tanova-ui/src/viewer.rs`) for `rgba`, `depth.Z`, grouped custom layers, and standalone custom channels, feeding exposure/gamma/channel-solo, the pixel probe HUD, and live Scopes analysis with safe RGBA fallback. See `CHANGELOG.md` and `V1_BUCKET.md` Milestone 52.

# Phase 14 (v0.8.8): Compositor UX Parity & Viewer Accuracy

**Complete (Milestones 53-58).**

- [x] **Milestone 53 (Complete):** Compositor UX Parity & Viewer Accuracy — inline auto-splicing, `Grade` master slider + R/G/B/A vector split toggle + `channels`, opaque `[RGB]` default Viewer vs `[RGBA]` checkerboard. See `CHANGELOG.md` and `V1_BUCKET.md` Milestone 53.
- [x] **Milestone 54 (Complete):** Dope Sheet Tab, Roto Key Visibility & Weighted Cubic Bezier Handles - interactive Dope Sheet tab for numeric and Roto keys, safe Roto key deletion, weighted Curve Editor Bezier handles with `u`/`v` TCL round-trip, and live `PreviewKnob` retiming. See `CHANGELOG.md` and `V1_BUCKET.md` Milestone 54.
- [x] **Milestone 55 (Complete):** Batched GPU Tile Dispatches, `TileStorage::GpuResident` & Expanded ROI / Smart `Fit` - batched `Grade`, `Merge2`, `Blur`, `Glow`, and bilinear `Transform` dispatch, zero-readback `GpuResident` chaining, expanded `ViewportRoi` culling with Smart `Fit`, progressive partial-ROI Viewer uploads, pre-paint pan/zoom, and parallel 4K `ColorCorrect` / `CheckerBoard2`. See `CHANGELOG.md` and `V1_BUCKET.md` Milestone 55.
- [x] **Milestone 56 (Complete):** GPU `Defocus` (`DEFOCUS_WGSL`), GPU Higher-Order Spatial Filters & Cooperative Mid-Encode EXR Cancel - batched elliptical disk GPU defocus with TDR-safe chunking and CPU parity, all-filter GPU resampling for `Transform` and `CornerPin2D`, and cooperative mid-encode EXR/still cancellation with fallible exporter reads and typed cancel/error diagnostics. See `CHANGELOG.md` and `V1_BUCKET.md` Milestone 56.
- [x] **Milestone 57 (Complete):** 2D Patch Tracker (`Tracker` Node) - pure-Rust ZNCC 2D patch tracking with integral-image search, two-level pyramid, and parabolic subpixel refinement, similarity and four-point homography solvers, the 45th built-in `Tracker` cartridge with four tracks and `none`/`stabilize`/`match_move`/`corner_pin_match`/`corner_pin_stabilize` modes, a background tracking worker with single-undo nested `Batch` commits and cancel-prefix commits, atomic export baking to `Transform`/`CornerPin2D`, interactive Viewer gizmos/trails/zoom loupe, dedicated Properties transport/track table/export preset, and clone-root/proxy/playhead/cache fixes. See `CHANGELOG.md` and `V1_BUCKET.md` Milestone 57.
- [x] **Milestone 58 (Complete):** Basic `RotoPaint` & `v0.8.8` Release Preparation - pure-Rust CPU dab-based `RotoPaint` (46th built-in cartridge) with `Brush`/`Clone`/`Reveal`/`Eraser` tools, single-frame/all-frames/frame-range lifetimes, Viewer overlay and Properties stroke manager, schema-2 `roto_paint` feature protection, review hardening, and thin-LTO release profile optimization for `v0.8.8`. See `CHANGELOG.md` and `V1_BUCKET.md` Milestone 58.

# Phase 14–16 Pre-v1.0 Roadmap Pointer

The remaining pre-`v1.0.0` work is tracked in `V1_BUCKET.md` §12 ("Rolling Pre-`v1.0.0` Phase Map"):

- **Phase 14 (`v0.9.0` — Daily FX Depth, Live Expressions & Animation Tools):** `Grain`/`Noise`, `HueCorrect`/`HueShift`, `STMap`, `Text`, basic `RotoPaint`, live per-frame TCL expressions (`=`), Node Cloning (`Alt+K`), Dope Sheet tab, Viewer Scopes, `Group`/Gizmo sub-graphs, and weighted cubic Bezier handles + Roto curve visibility.
- **Phase 15 (`v0.9.5` - GPU Residency, Extensibility & Ecosystem):** batched GPU tile dispatches + `TileStorage::GpuResident` + `DEFOCUS_WGSL` + GPU higher-order filters, `Merge2` `also_merge`, parallel DAG branch evaluation, expanded ROI culling / smart `Fit`, Extensible Node Data Model, 2D `Tracker` shipped in Milestone 57 (planar/extended tracking and expression knob linking remain optional future work), optional external `.ocio`, and out-of-process sandboxed OpenFX (`.ofx`) discovery probe + thin C-ABI host.
- **Phase 16 (`v1.0.0` — Release Hardening & Polish):** optional review-video bridge (`.mp4`/`.mov`/ProRes), full CLI/headless parity audit, Windows code signing, cross-platform disk preflight + cooperative mid-encode cancel, `perf_parity` debug-runtime fix, final `.tnv`/`.nk` round-trip and 4K/8K stress sign-off, and the `v1.0.0` launch.
