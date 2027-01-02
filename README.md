<img alt="Tanova" src="assets/icons/tanova-logo-dark.svg#gh-dark-mode-only" width="320">
<img alt="Tanova" src="assets/icons/tanova-logo-light.svg#gh-light-mode-only" width="320">

**v0.8.8 - Node-based compositing in Rust**

Tanova is a lightweight, open-source, node-based 2D VFX compositor built in Rust, made for Windows and Linux. It runs on everyday laptops—not just high-end studio workstations—so solo artists, freelancers, and hobbyists can build compositing graphs, preview them live, and render to disk without a heavy studio stack. Everything is built in plain Rust with no bundled Python, Qt, or browser engine, so the binary stays small and startup stays fast.

Tanova is in active pre-1.0 development (`v0.8.8`). Pre-built installers and portable bundles are available for Windows and Linux on the [Releases page](https://github.com/GMNEdits/Tanova/releases/latest), or you can build it once with Rust from source.

[Highlights](#highlights) | [Available nodes](#available-nodes-46) | [Download & install](#download--install-v088) | [Build from source](#build-from-source) | [Command-line render & benchmark](#command-line-render--benchmark) | [Current limitations](#current-limitations-v088) | [License](#license--trademark-notice) | [Architecture](ARCHITECTURE.md) | [Roadmap](ROADMAP.md) | [Changelog](CHANGELOG.md)

## Highlights

- **Dope Sheet & weighted Bezier handles:** Edit numeric and animated `Roto` shape keys together in the Dope Sheet tab with sliding, range stretching, copy/paste, and safe Roto key deletion, and shape numeric curves with weighted cubic Bezier `u`/`v` handles, `Ease`, `Reverse`, and multi-node `All` view in the Curve Editor.
- **Batched GPU rendering & ROI:** Batched `Grade`, `Merge2`, `Blur`, `Glow`, and `Transform` GPU dispatches, zero-readback `TileStorage::GpuResident` chaining for `Grade` and `Merge2`, GPU `Defocus` (`DEFOCUS_WGSL`) plus all-filter GPU `Transform`/`CornerPin2D` resampling, expanded `ViewportRoi` culling with Smart `Fit`, and progressive partial-ROI Viewer uploads.
- **2D Patch Tracker:** Track up to four points with pure-Rust ZNCC matching, similarity and four-point homography motion solving, a background tracking worker with single-undo commits, interactive Viewer gizmos with a pixel zoom loupe, and atomic export baking to `Transform` or `CornerPin2D`.
- **Basic `RotoPaint`:** Paint, clone, reveal, and erase freehand strokes directly in the Viewer with `Brush`, `Clone`, `Reveal`, and `Eraser` tools, single-frame/all-frames/frame-range lifetimes, a dedicated Properties stroke manager, and schema-2 project feature protection.
- **Familiar node workflow:** Spawn nodes with single keys (`R`, `W`, `C`, `G`, `B`, `T`, `M`, `O`, `K`, `.`, `Z`), categorized `+ Add Node` / right-click menus, or `Tab` search; view two points at once with `1`/`2` comparison slots and A/B Wipe (`W`), bypass nodes with `D`, frame a selection with `F`, rename with `N`, auto-align with `L`, swap inputs with `Shift+X`, wrap a selection in a `BackdropNode` with `Shift+B`, and drop a node onto an existing wire to splice it in. Open Project Settings with `S`.
- **Dual viewers, Viewer Scopes & studio themes:** Toggle `1V` / `2V` independent Viewer panes, switch between `Viewer Node` mode and wire-free `Direct Target` mode, and choose from three themes: `Classic`, `Slate`, or `Midnight`. Open the zero-idle-cost `Scopes` dock for live Histogram, Waveform, RGB Parade, and Vectorscope traces, and select non-RGBA AOV layers (`depth.Z` and custom pass groups) directly from the Viewer toolbar.
- **Roto, Keying & Daily FX:** Draw and edit Bezier masks in the Viewer with `Roto`, including multiple shapes, subtractive holes, configurable workflow presets, feather, and shutter-sampled motion blur. Pull green/blue screens with `ChromaKey` and `Keyer`, refine mattes with `Erode` and `EdgeBlur`, and build daily FX with `Noise`, `Grain`, `HueShift`, `STMap`, and smooth `ab_glyph` vector `Text` typography (`sans`/`serif`/`mono`/`bitmap` presets plus an in-app font browser).
- **Color pipeline, AOVs & `.cube` LUTs:** Pure-Rust `ColorSpace` transforms (`Linear`, `sRGB`, `Rec.709`, `Cineon`, `LogC3`, `ACEScg`), Adobe `.cube` 1D/3D LUT support via `CubeLUT`, `Copy` / `Shuffle` / `Merge2` `also_merge` multi-layer AOV routing, and `colorspace` tags on `Read` and `Write`. Viewer display transforms (`Linear`, `sRGB`, `Rec.709`, `ACES`) with `R`/`G`/`B`/`A` channel soloing for quick channel checks.
- **Animation, Live Expressions & Curve Editor:** Live keyframe animation with `[+K]`/`[K]` indicators, kernel-side per-frame TCL expressions (`[frame]`, `[value ...]`), linked node cloning (`Alt+K`) with `Unlink`, an interactive Curve Editor tab for dragging keyframes and switching `Smooth`/`Linear`/`Constant` interpolation with Bezier tangent handles, atomic drag undo, per-knob and universal Properties `Reset`, and a Node Graph Minimap (`[Map]` toggle) for panning large graphs.
- **Built for modest laptops:** Viewer Proxy at `1:1`, `1:2`, or `1:4` resolution (`Ctrl+P`) keeps playback smooth on HD footage, safe `N - 2` multi-threading leaves CPU threads free for your OS and browser, an automatic 1–2 GiB RAM cap with one-click `Purge` prevents runaway memory use, byte-aware GreedyDual-Size mid-graph `OpHash` caching (`512 MiB` default cap) reuses upstream nodes, and per-node render timing bars let you spot slow nodes at a glance.
- **Projects, image I/O & live export:** Native `.tnv` projects with versioned atomic saves, Save / Save As overwrite protection, transactional open, and idle background auto-save plus confirmed autosave recovery. A Recent Projects list and portable project-relative media paths keep graphs intact when folders move. Direct `.nk` script import keeps unsupported nodes intact as safe pass-throughs. Read and write multi-channel 32-bit float OpenEXR sequences, including half-float output with `ZIP`/`PIZ`/`DWAA` compression controls, plus `PNG`, `JPEG`, and `TIFF` stills. An interactive Write render dialog shows live progress, ETA, cancel, and resume.
- **Headless CLI & cross-platform desktop apps:** `tanova-cli` for headless rendering and the built-in `1920x1080` speed benchmark, `--version` flags on both `tanova-app` and `tanova-cli`, `.tnv` file-open support, and native Windows/Linux release packages.

## Available Nodes (46)

| Category | Nodes |
|---|---|
| I/O & Generators | `Read`, `Write`, `Constant`, `CheckerBoard2`, `Ramp`, `Noise`, `Text` |
| Color & Alpha | `Grade`, `ColorCorrect`, `HueShift`, `Saturation`, `Clamp`, `Invert`, `Premult`, `Unpremult`, `Copy`, `Shuffle`, `Colorspace`, `CubeLUT` |
| Merge & Routing | `Merge2`, `Switch`, `Dot`, `Viewer` |
| Spatial & Transform | `Transform`, `CornerPin2D`, `Tracker`, `STMap`, `Crop`, `Reformat`, `Mirror` |
| Filters & Effects | `Blur`, `Defocus`, `Glow`, `Erode`, `EdgeBlur`, `Grain` |
| Time & Organization | `TimeOffset`, `FrameHold`, `BackdropNode`, `StickyNote`, `NoOp` |
| Keying & Masking | `Roto`, `RotoPaint`, `ChromaKey`, `Keyer` |
| Utility | `Dummy` |

Tanova registers 46 cartridges, including 45 artist-facing nodes and the internal `Dummy` cartridge.

Single-key spawn shortcuts: `R` Read, `W` Write, `C` Constant, `G` Grade, `B` Blur, `T` Transform, `M` Merge2, `O` Roto, `K` ChromaKey, `.` Dot, `Z` BackdropNode (also `Shift+B` to wrap a selection).

## How Tanova Is Built

Tanova keeps the engine small and every effect isolated:

- **Core + Isolated Nodes:** A small central engine handles wiring, undo/redo, caching, and memory limits without knowing any image math; every visual effect plugs in as its own separate file, so adding a new effect cannot break the core engine.
- **Crash Safety ("Airbag"):** If a node hits a bad value or runs out of memory, Tanova catches the fault, flags that single node, and keeps the app running instead of closing.
- **Non-Blocking Engine:** Image rendering runs on a background worker while the interface stays separate and responsive, using 256×256 tiled 32-bit linear float images and GPU compute (`wgpu`) where available.

Tanova is an 8-crate workspace:

| Crate | Purpose |
|---|---|
| `tanova-kernel/` | Node graph, undo/redo, live TCL expressions, cache, memory cap, and crash isolation |
| `tanova-render/` | Tiled 32-bit image math, GPU compute shaders (`wgpu`), multi-threading, Viewer Scopes engine, 2D tracking and paint, display transforms, and pure-Rust ColorSpace / `.cube` LUT engine |
| `tanova-nodes/` | 46 registered cartridges, including 45 artist-facing nodes and the internal `Dummy` cartridge |
| `tanova-io/` | OpenEXR image sequence and PNG/JPEG/TIFF still reading/writing and background disk cache |
| `tanova-parse/` | `.tnv` and `.nk` script parser, expressions, and animation curves |
| `tanova-ui/` | Node Graph, Dual Viewers, Scopes, Curve Editor, Dope Sheet, Properties panel, and themes (`egui`) |
| `tanova-app/` | Main desktop application |
| `tanova-cli/` | Headless command-line renderer and 1080p speed benchmark |

For deep technical rules, see [`ARCHITECTURE.md`](ARCHITECTURE.md). For the rolling feature plan, see [`V1_BUCKET.md`](V1_BUCKET.md) and [`ROADMAP.md`](ROADMAP.md). For release notes, see [`CHANGELOG.md`](CHANGELOG.md).

## What's New in v0.8.8

**v0.8.8 milestone highlights**

- **Compositor UX parity & Viewer accuracy (M53):** Added inline wire auto-splicing on node spawn, a `Grade` master slider with R/G/B/A vector split toggle and `channels` mode, and an opaque `[RGB]` default Viewer versus `[RGBA]` checkerboard.
- **Dope Sheet & weighted Bezier handles (M54):** Added the interactive Dope Sheet tab for numeric and animated `Roto` keys (sliding, range stretching, copy/paste, and safe Roto key deletion), plus weighted cubic Bezier `u`/`v` handles in the Curve Editor.
- **Batched GPU acceleration, GPU Defocus & ROI (M55-M56):** Batched `Grade`/`Merge2`/`Blur`/`Glow`/`Transform` GPU dispatches, zero-readback `TileStorage::GpuResident` chaining, GPU `Defocus` (`DEFOCUS_WGSL`), all-filter GPU `Transform`/`CornerPin2D` resampling, expanded `ViewportRoi` culling with Smart `Fit`, progressive partial-ROI Viewer uploads, and cooperative mid-encode EXR cancellation.
- **2D Patch Tracker (M57):** Added a 4-point pure-Rust ZNCC `Tracker` node with similarity and homography solvers, a cooperative background tracking worker with single-undo commits, interactive Viewer gizmos and pixel zoom loupe, and one-click `Transform`/`CornerPin2D` export baking.
- **Basic `RotoPaint` & thin-LTO release builds (M58):** Added freehand `Brush`, `Clone`, `Reveal`, and `Eraser` painting directly in the Viewer with `Ctrl+Click` clone source picking, per-frame/all-frames/frame-range lifetimes, a dedicated Properties stroke manager, schema-2 feature protection, and thin-LTO release builds (`lto = "thin"`, `codegen-units = 1`).

**v0.8.7 milestone highlights**

- **Viewer Scopes and AOV inspection.** A zero-idle-cost `Scopes` dock shows Histogram, Waveform, RGB Parade, and Vectorscope traces, while the Viewer toolbar selects non-RGBA AOV layers such as `depth.Z` and custom pass groups.
- **Daily FX and vector Text.** Added deterministic `Noise`, `Grain`, `HueShift`, and `STMap` cartridges, plus smooth `ab_glyph` vector `Text` typography with `sans`/`serif`/`mono`/`bitmap` presets and an in-app font browser.
- **Live expressions and safer workflows.** Added kernel-side per-frame TCL expressions, linked node cloning, full-state clipboard, Save / Save As overwrite protection, transactional project open, and confirmed autosave recovery.
- **Roto and Merge2 routing polish.** Added configurable Roto workflow presets, `M` mask ports on `ColorCorrect` and `Invert`, premultiplied `cutout` and matte `combine` modes, corrected feather ranges, inverted mask bounds, and `Merge2` `also_merge` AOV routing.

**v0.8.6 patch highlights**

- **Windows Light Mode fix.** Dark studio visuals stay pinned against Windows OS Light Mode, with explicit dark foreground and separator colors.
- **`Read` sequence and recovery hardening.** Lone numeric stills stay literal, sequence detection requires real contiguous frame neighbors, playback holds `first..=last`, and `[Browse]` / `[Reload]` / path edits clear cached failures immediately.
- **`Roto` mask bounds and shape closing.** Standalone `Roto` shapes outside `1920x1080` now mask larger plates correctly in `Merge2 (mask)`, and open shapes close by double-click or a wider `14 px` start-point snap with Properties hints.

**v0.8.5 milestone features**

- **Dual Viewers.** A `1V` / `2V` toggle hosts two independent Viewer panes with per-pane channels, zoom/pan, proxy, ROI, and active slot bindings, while a single shared timeline keeps playback in sync.
- **Properties overhaul.** A full-height collapsible right rail plus `Props` (`Ctrl+I`), persistent `WorkspacePreferences` with a `Ctrl+,` modal, trademark-free `Stack` / `Focus` layouts, 1-row vector-icon card headers, `Single Active + Pinned`, and `Controls | Settings` sub-tabs.
- **Daily workspace.** Project Settings (`S`), Node Rename (`N`), Viewer A/B Wipe (`W`), `Auto-Align` (`L`), and auto-growing `StickyNote` / `NoOp` organization nodes.
- **Daily I/O and nodes.** PNG, JPEG, and TIFF still-image I/O, EXR half-float plus ZIP/PIZ/DWAA export controls, and the `Copy`, `Erode`, `Keyer`, and `EdgeBlur` daily compositing nodes.
- **Stability and performance.** A byte-budgeted EXR frame cache with cooperative eviction, 4K multi-part and overscan fidelity, `PlaybackRamCache` budgeting, Windows disk-space preflight, and faster render paths.
- **Desktop packaging.** A native title-bar app icon, Linux dock matching via `app_id` / `StartupWMClass`, and verified pure-Rust Windows PE `.ico` embedding for the executable and shortcuts.

## Download & Install (v0.8.8)

Pre-built packages are available on the [Releases page](https://github.com/GMNEdits/Tanova/releases/latest):

**Windows**
- `tanova-v0.8.8-windows-x86_64-setup.exe` - Guided installer (Start Menu/Desktop shortcuts, `.tnv` file association, uninstaller).
- `tanova-v0.8.8-windows-x86_64.zip` - Portable archive (extract and run `tanova-app.exe` or `tanova-cli.exe`).

**Linux**
- `tanova-v0.8.8-linux-x86_64.AppImage` - Single-file portable app:
  ```bash
  chmod +x tanova-v0.8.8-linux-x86_64.AppImage
  ./tanova-v0.8.8-linux-x86_64.AppImage
  ```
- `tanova-v0.8.8-linux-x86_64.tar.gz` - Portable tarball including `install.sh` / `uninstall.sh`, `.desktop` entry, and `.tnv` MIME registration.

**Verification**
- `SHA256SUMS.txt` is published with every release. Verify with `sha256sum -c SHA256SUMS.txt` on Linux or `Get-FileHash -Algorithm SHA256` on Windows.

Windows binaries are currently unsigned, so Windows SmartScreen may show a one-time "More info → Run anyway" prompt on first launch.

## Build from Source

Pre-built packages are the easiest way to run Tanova, but you can also build from source with the current stable Rust toolchain.

### Windows (Step-by-Step)

1. Download and run `rustup-init.exe` from [https://rustup.rs](https://rustup.rs). When asked about **Visual Studio C++ Build Tools**, choose the default option (`1`) so Windows can compile native apps.
2. Close and reopen Command Prompt after installation finishes (so `cargo` is recognized), then verify with `cargo --version`.
3. Clone the repository:

   ```bash
   git clone https://github.com/GMNEdits/Tanova.git
   ```

   Open Command Prompt inside the folder containing `Cargo.toml` and run:

   ```bash
   cargo run --release -p tanova-app
   ```

   The desktop opens a starter graph, `Constant → Grade → Viewer`. Select `Grade` and adjust its gain in the properties panel to see the result in the viewer. Press `Tab` over the graph canvas to search for a node.

   The first build takes a few minutes; later launches open in seconds.

### Linux (Ubuntu / Debian & General)

1. Install Rust via [https://rustup.rs](https://rustup.rs) (`curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh`), then reopen your terminal (or run `source "$HOME/.cargo/env"`).
2. Install required GUI/Vulkan libraries (Ubuntu/Debian example):

   ```bash
   sudo apt-get update && sudo apt-get install -y libxkbcommon-dev libwayland-dev libxcb-shape0-dev libxcb-xfixes0-dev libxcb-render0-dev libvulkan1 mesa-vulkan-drivers pkg-config
   ```

3. Clone the repo:

   ```bash
   git clone https://github.com/GMNEdits/Tanova.git
   ```

   Enter the folder and launch:

   ```bash
   cargo run --release -p tanova-app
   ```

   The first build takes a few minutes; later launches open in seconds.

### Command-Line Render & Benchmark

- Headless EXR render:

  ```bash
  cargo run --release -p tanova-cli -- --script shot.tnv --frame 1 --out-exr out.0001.exr
  ```

- Built-in 1080p speed check:

  ```bash
  cargo run --release -p tanova-cli -- --bench-1080p
  ```

- Check version:

  ```bash
  cargo run --release -p tanova-app -- --version
  cargo run --release -p tanova-cli -- --version
  ```

- Run the full test suite locally (serial, deterministic):

  ```bash
  RUST_TEST_THREADS=1 cargo test --workspace
  ```

## Current Limitations (v0.8.8)

- **Unsigned Windows binaries:** Windows SmartScreen may show an unknown-publisher warning on first launch (click "More info → Run anyway").
- **Image sequences & stills only (OpenEXR, PNG, JPEG, TIFF):** No MP4, MOV, or ProRes video import/export yet.
- **No OpenColorIO (`.ocio`) or OpenFX (`.ofx`) plugins yet:** Built-in pure-Rust ColorSpace transforms and `.cube` 1D/3D LUTs are included; optional `.ocio` and sandboxed `.ofx` support are planned before `v1.0`.
- **Curve Editor & Dope Sheet:** Numeric curves support weighted cubic Bezier handles, and the Dope Sheet edits numeric and animated `Roto` shape keys. Editing remains limited to the built-in curve controls and keyframe operations.
- **2D Patch Tracker:** CPU ZNCC tracking supports four tracks and single-channel matching with `Transform`/`CornerPin2D` export; planar tracking, occlusion recovery, and a GPU tracker shader are not included.
- **Basic `RotoPaint`:** Freehand `Brush`/`Clone`/`Reveal`/`Eraser` strokes rasterize on the CPU in sequential list order; stylus pressure, per-stroke blend modes, stroke reordering/groups, and a WGSL compute shader are not included.
- **Schema 2 projects:** Projects using `RotoPaint` or other schema-2 features require a newer reader and are rejected by older schema-1 builds instead of silently dropping data.
- **Partial `.nk` compatibility:** Unsupported proprietary nodes are preserved safely as pass-through nodes. Live per-frame TCL expressions (`[frame]`, `[value ...]`) are now supported, while `Group` sub-graphs and Python scripting are not yet active.

## License & Trademark Notice

Dual-licensed under **MIT** (`LICENSE-MIT`) or **Apache-2.0** (`LICENSE-APACHE`).

Nuke is a registered trademark of Foundry. DaVinci Resolve and Fusion are registered trademarks of Blackmagic Design. Tanova is an independent open-source project and is not affiliated with, endorsed by, or sponsored by Foundry or Blackmagic Design.
