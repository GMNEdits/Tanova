# Tanova V1 Feature and Architecture Plan

Current release: `v0.8.7` (Milestones 47-52), shipping 2026-12-19. See [the roadmap](ROADMAP.md#phase-13-v085-stability-4k-hardening-daily-io--core-workspace) and [release notes](CHANGELOG.md#087---2026-12-19).

\> \*\*Purpose:\*\* A flexible master checklist of features, architectural upgrades, performance budgets, and known traps between \*\*\`v0.6.0\`\*\* and a rock-solid \*\*\`v1.0.0\`\*\*.

\>

\> \*\*How to use this file:\*\* Do \*\*not\*\* lock future version numbers in advance. After each release (\`v0.6.5\`, \`v0.7.0\`, \`v0.7.5\`, ...), review this file, log new discoveries in the \*\*Parking Lot\*\*, and pull the next highest-value slice into \`ROADMAP.md\`.

\---

\## 1. Product Identity \& Release Philosophy

\- \*\*92–93% Nuke Familiarity + 7–8% Modern Improvements:\*\* Keep node names, keyboard shortcuts, workflow habits, and linear math familiar to Nuke artists, while smoothing out friction points where a cleaner design makes daily compositing faster.

\- \*\*Built for Solo Artists, Freelancers \& Students:\*\* Runs smoothly on modest laptops without studio GPUs, high RAM, or gigabytes of bundled LUT/plugin bloat.

\- \*\*Rolling \`.5\` Release Cadence:\*\* Ship small, fully verified increments (\`v0.6.0\` -\> \`v0.6.5\` -\> \`v0.7.0\` -\> \`v0.7.5\` -\> ... -\> \`v1.0.0\`). Every \`.5\` release must pass automated gates and live GUI verification before tagging.

\- \*\*Lean Core Principle:\*\* Core app stays pure compiled Rust (\~20–40 MB binary, \<1s startup). Heavy studio assets (external \`.ocio\` configs, third-party \`.ofx\` bundles) remain optional external files on the user's disk.

\---

\## 2. Baseline Hardware \& "Speed Contract"

All budgets are measured on our daily reference laptop with the OS and browser tabs open beside Tanova:

\- \*\*Reference Machine:\*\* Intel Core i5-10310U (4 physical cores / 8 threads), 16 GiB RAM, SSD, integrated graphics.

\| Metric \| Target Budget \| Guardrail \|

\| :--- \| :--- \| :--- \|

\| \*\*Core Binary Size\*\* \| \~20 MB – 40 MB \| No bundled Qt, Python runtime, browser engine, or giant LUT packs \|

\| \*\*RAM (Idle / Small Comp)\*\* \| \~80 MB – 150 MB \| Lightweight startup with no heavy background frameworks \|

\| \*\*RAM Ceiling (1080p Comp)\*\* \| 2.0 GiB default (auto-lowered on 8 GiB PCs) \| Enforced by \`MemoryGovernor\`; zero SSD swap thrashing \|

\| \*\*GPU / VRAM Usage\*\* \| \~30 MB – 80 MB (integrated graphics) \| Standard display + UI only; no dedicated studio GPU required \|

\| \*\*CPU Worker Cap\*\* \| Max 4–6 threads (\`total - 2\`) \| Always leave \*\*2 threads free\*\* so OS, mouse, and browser stay smooth \|

\| \*\*Idle CPU Usage\*\* \| \~0% when not dragging/playing \| Quiet laptop fans and low battery draw while idle \|

\| \*\*Interactive Drag (1080p, \`1:2\` Proxy)\*\* \| \< 25–33 ms / frame \| Smooth live knob, handle, and shape editing on HD footage \|

\| \*\*Interactive Drag (1080p, \`1:1\` Full)\*\* \| \< 50–80 ms / frame \| Usable full-res tweaking on typical stacks \|

\| \*\*Auto-Save Write Time\*\* \| \< 20 ms (background SSD write) \| Never stutter the UI thread during edits \|

\| \*\*\`Write\` Sequence RAM\*\* \| Flat across 500+ frames \| Free each frame immediately after atomic write to disk \|

\---

\## 3. Workflow \& Quality Gates (Every Ticket \& Release)

1\. \*\*Challenge Before Coding:\*\* Review every plan for architectural walls, undo traps, and memory spikes before writing code.

2\. \*\*Standard 5 Local/CI Gates (Zero Failures Allowed):\*\*

   \- \`cargo fmt --check\`

   \- \`cargo clippy --workspace --all-targets -- -D warnings\`

   \- \`cargo test --workspace\`

   \- \`cargo run -p tanova-cli -- --check-headless\`

   \- \`cargo run -p tanova-app -- --check-headless\`

3\. \*\*Measure, Don't Guess (Profiler + 1080p Benchmark Gate):\*\* Add automated 1080p render timing benchmarks and profile slow hotspots directly whenever performance slips, catching O(R²) loops or hidden allocations before live testing.

4\. \*\*Golden Pixel-Diff Checks:\*\* Maintain reference-image pixel-diff regression tests so speed optimizations and refactors never silently alter rendered output.

5\. \*\*Fresh-Eyes Review (Heavy Milestones):\*\* On high-risk changes (multi-threading, \`Roto\`, \`OCIO\`, \`OpenFX\`), run a read-only audit from a second worktree/agent hunting for hangs, memory leaks, and Undo bugs.

6\. \*\*Periodic Architecture Cleanup:\*\* Before major new layers (like \`Roto\` or \`OpenFX\`), run a focused cleanup/refactor pass so core modules (\`viewer.rs\`, \`canvas.rs\`, \`bus.rs\`, \`ops.rs\`) stay clean and modular.

7\. \*\*CI \& Supply-Chain Hygiene:\*\* Set up and keep GitHub Actions CI + \`deny.toml\` (license \& advisory checks) green alongside local build and test jobs.

8\. \*\*Live GUI Check:\*\* Never commit or tag a release without real human interaction testing on the reference laptop.

\---

\## 4. Next Candidate Slice — \`v0.6.5\` (Safety, Speed \& Diagnostics) — SHIPPED (v0.6.5)

\*Goal: Make Tanova safe for real projects and fast on 1080p footage before adding heavier tools.\*

\- \[x\] \*\*Audit Previous Phases (\`v0.1.0\`–\`v0.6.0\`):\*\* Completed 2026-11-22 on \`ec6c171\`; all deferred items, save/memory gaps, and doc/repo drift folded into this file.

\### Milestone 25 — Bulletproof Save, \`.tnv\` Versioning \& Crash Recovery

\- \[x\] \*\*Nuke-Safe \`.tnv\` Schema Version:\*\* Emit a version comment header (e.g., \`# tanova\_schema 1\`) alongside TCL output so Nuke still opens \`.nk\`/\`.tnv\` files cleanly while Tanova validates and migrates its own schema version.

\- \[x\] \*\*Fix Optimistic Clean Save Bug:\*\* Keep \`is\_dirty = true\` until the kernel emits a confirmed \`ScriptSaved\` event; if saving fails, stay dirty and surface the error clearly.

\- \[x\] \*\*Same-Folder Atomic Save:\*\* Write to a hidden \`.tmp\` file in the \*\*same directory\*\* as the target \`.tnv\` and atomically rename it (avoids cross-filesystem rename errors and prevents 0-byte corruption on power loss).

\- \[x\] \*\*Idle Background Auto-Save \& Crash Recovery:\*\* Save snapshots into a dedicated OS app-data recovery folder (\`$XDG\_DATA\_HOME/tanova/recovery\` or \`\~/.local/share/tanova/recovery\`) only when idle + dirty (never mid-drag, never overwriting the user's real saved \`.tnv\`); delete recovery snapshots cleanly on normal exit; prompt \*\*"Restore Session / Discard"\*\* after an unclean exit.

\### Milestone 26 — Real RAM Budget, Purge Button, Safe Multi-Threading \& 1080p Speed Gate

\- \[x\] \*\*Real GUI \`MemoryGovernor\` Cap + Cooperative Eviction:\*\* Replace \`usize::MAX\` in the GUI with a safe \`2.0 GiB\` default cap (auto-scaled lower on machines with less RAM) and wire \`MemoryGovernor\` pressure to automatic \`Dag\` cache eviction so cached entries drop cleanly instead of failing allocations.

\- \[x\] \*\*Live RAM Indicator \& \`Purge RAM\` Button:\*\* Expose \`allocated\_bytes / max\_bytes\` from the kernel to the UI top bar with a one-click \*\*\`Purge RAM\`\*\* button that calls \`Dag::clear\_cache()\`.

\- \[x\] \*\*Safe Tile Multi-Threading (\`N - 2\` Threads):\*\* Parallelize heavy ops (\`Blur\`, \`Defocus\`, \`Glow\`, \`CornerPin2D\`) using a thread pool capped to leave \*\*2 threads free\*\* for OS/browser while staying deterministic and \`MemoryGovernor\`-safe.

\- \[x\] \*\*Per-Node Render Timings + 1080p Benchmark Gate:\*\* Record last evaluation ms per node (optional slow-node indicator/tooltip) and add automated \`1920×1080\` speed benchmarks.

\### Milestone 27 — Full-Res-Safe Viewer Proxy (\`1:1\` / \`1:2\` / \`1:4\`) \& Repo Hygiene

\- \[x\] \*\*Viewer Proxy Mode (\`1:1\` / \`1:2\` / \`1:4\`):\*\* Viewer toolbar selector + clear \`PROXY 1:2\` / \`PROXY 1:4\` badge; \`Write\` always exports full-res; all spatial knobs, keyframes, radii, and Viewer handles remain in \*\*full-resolution logical units\*\* while the engine scales math via \`proxy\_scale\`. Implemented and live-GUI verified on `v0.6.5-testing`.

\- \[x\] \*\*Repo Hygiene:\*\* Fix \`Cargo.toml\` repository URL (\`tanova/tanova\` -\> \`GMNEdits/Tanova\`) and add root \`LICENSE-MIT\` / \`LICENSE-APACHE\` files (merged from `codex-nodes` on `v0.6.5-testing`).

\- \[x\] \*\*Remaining Cleanup:\*\* Removed the unused duplicate \`RamCache\` and synced the \`README.md\` / \`CHANGELOG.md\` limitations.

\---

\## 5. Flexible V1 Feature Buckets (Unassigned — Pick Per Release)

\### Bucket A — Export, Caching, Architecture \& Reliability UX

\- \[x\] \*\*\`Write\` Render Progress Dialog \& Interruptible Export (Milestone 31, commit `d8ff939`):\*\* Configure the range, step, and proxy scale, monitor elapsed time and ETA, and cancel an export. Output directories are created automatically, free space is checked when available, and each EXR frame is written atomically.

\- \[x\] \*\*\`Write\` Sequence Resume / Checkpoint (Milestone 31, commit `d8ff939`):\*\* Resume an interrupted sequence by skipping existing nonempty frames.

\- \[x\] \*\*File Browser \& Workspace UX:\*\* Add an \*\*"All files"\*\* toggle (beyond \`.tnv\`/\`.nk\`/\`.exr\`) and a \*\*Recent Projects\*\* list.

\- \[x\] \*\*Smart Duplicate / Paste Placement:\*\* Place duplicated or pasted nodes near the cursor (or with a configurable offset) instead of the hardcoded \`(40, 40)\` cascade offset.

\- \[x\] \*\*Upstream (Mid-Graph) Node Cache Tuning:\*\* Strengthen existing Blake3 \`OpHash\` mid-graph caching (currently entry-count bounded at \`64\`) with byte-aware eviction and verify unchanged upstream nodes (\`Roto\`, \`Defocus\`, \`Read\`) are reused reliably when tweaking downstream nodes (and without nuking reusable static upstream nodes needlessly during \`Write\`).

\- \[x\] \*\*Bounded Viewer Playback RAM Cache:\*\* Cache rendered timeline frames under \`MemoryGovernor\` with a green cached-frame bar on the timeline for smooth real-time playback.

\- \[x\] \*\*Region of Interest (ROI) Optimization:\*\* Avoid evaluating off-screen or cropped upstream pixels when zoomed in or cropped.

\- \[x\] \*\*GPU-Ready Buffer Discipline (Milestone 39):\*\* Keep tiled raster/buffer abstractions clean and decoupled from CPU-only assumptions so optional GPU acceleration can be added later without rewriting all 29+ nodes. Added grow-only reusable \`GpuScratchBuffers\` with single-submit compute/staging in \`tanova-render/src/shader.rs\` alongside decoupled \`TileBuffer\` abstractions.

\- \[x\] \*\*Node Error Badges \& Missing-Media UX (Milestone 28):\*\* Clear red error highlight + hover reason on broken nodes (missing file, bad LUT, degenerate warp, plugin error) instead of silent black frames.

\- \[x\] \*\*Project-Relative Media Paths:\*\* Support paths relative to the \`.tnv\` file alongside absolute paths so moving a project folder doesn't break \`Read\` nodes.

\### Bucket B — Shared Viewer Tools, Masking \& Keying

\- \[x\] \*\*Shared Viewer Tool / Overlay Layer (Milestone 28, commit 0d60c2e):\*\* Refactor \`CornerPin2D\` handles out of \`viewer.rs\` into a reusable gizmo/overlay architecture (enabling \`Roto\` plus optional \`Transform\` TRS/pivot, \`Crop\` box, and \`Ramp\` endpoints).

\- \[x\] \*\*Alpha \& Premultiplication Audit (Milestone 28):\*\* Verify \`Merge\`, \`Grade\`, \`Blur\`, \`Defocus\`, \`Premult\`, and \`Unpremult\` against standard linear compositing rules before shipping \`Roto\` / \`ChromaKey\` (eliminate dark fringes and white edge halos).

\- \[ \] \*\*Extensible Node Data Model (open — Phase 15):\*\* Extend knob/parameter storage beyond fixed primitives to cleanly hold animated Bezier shapes (\`Roto\`) and dynamic runtime parameters (\`OpenFX\`), so plugin knobs can be created/destroyed at runtime without touching the static \`Knob\` enum.

\- \[x\] \*\*Interactive \`Roto\` Node (Milestone 29, commit `09a41b3`):\*\* Draw closed Bezier/polygon masks directly in the Viewer, drag points \& tangents, animate over time, feather/opacity/invert, and wire into any node's \`M\` mask port.

\- \[x\] \*\*\`ChromaKey\` Node (Milestone 30, commit `a46d77c`):\*\* Screen-color picker, screen balance, clip black/white matte cleanup, edge softness, and green/blue spill suppression.

\- \[x\] \*\*Curve Editor Depth \*(Optional for V1)\*:\*\* Draggable Bezier tangent handles, multi-key box selection, and Dope Sheet multi-node re-timing.

\- \[x\] \*\*2D \`Tracker\` / Point Tracking (Milestone 57):\*\* Shipped the 45th built-in \`Tracker\` cartridge with pure-Rust CPU ZNCC patch matching (\`luminance\`/\`red\`/\`green\`/\`blue\`, integral-image search, two-level pyramid, parabolic subpixel fit), four-track similarity and four-point homography solvers, \`none\`/\`stabilize\`/\`match_move\`/\`corner_pin_match\`/\`corner_pin_stabilize\` warp modes through the GPU spatial filter path, background tracking worker with single-undo keyframe commits and cancel-prefix commit, atomic export bake to \`Transform\` / \`CornerPin2D\`, and interactive Viewer gizmos/trails/zoom loupe plus dedicated Properties transport, track table, and export preset. Planar tracking, occlusion recovery, a GPU ZNCC compute shader, and live expression knob linking are not included.

\### Bucket C — Lightweight Color Management \& Optional OCIO

\- \[x\] \*\*Built-In Pure-Rust Color Pipeline:\*\* Fast built-in transforms (Linear, sRGB, Rec.709, common camera Log curves) + explicit color-space tags on \`Read\`, \`Viewer\`, and \`Write\`.

\- \[x\] \*\*Pure-Rust \`LUT\` Node (\`.cube\`):\*\* Full 1D (\`LUT\_1D\_SIZE\`) and 3D (\`LUT\_3D\_SIZE\`, e.g., 33³ / 65³) \`.cube\` parser \& tetrahedral/trilinear interpolator supporting \`DOMAIN\_MIN\`, \`DOMAIN\_MAX\`, and \`TITLE\`.

\- \[ \] \*\*Optional External OpenColorIO (\`.ocio\`) (open — Phase 15):\*\* Opt-in external \`.ocio\` config loading (\`OCIOColorSpace\` / \`OCIODisplay\`) without bundling multi-GB studio LUTs or forcing heavy C++ builds on every contributor. **Blocker to plan around:** the crates.io \`opencolorio\` crate is a \`0.1.0\` placeholder, while upstream OCIO is v2.5+/v2.6+; a real implementation needs custom C-ABI/C++ bindings behind a default-off feature flag, keeping the core pure-Rust build intact.

\### Bucket D — Safe OpenFX (OFX) Plugins \& Presets

\- \[ \] \*\*Isolated Plugin Discovery \& Startup Probe:\*\* Scan standard system OFX paths using a separate probe check + blocklist so broken or oversized \`.ofx\` bundles never crash Tanova on startup.

\- \[ \] \*\*Thin C-ABI OFX 1.x Host Layer:\*\* Map OFX parameters to dynamic Tanova knobs (guarding against 2D point-parameter coordinate quirks), support plugin presets (save/load), allocate safe worker stack sizes (e.g., 16 MB for stack-heavy C++ plugins), and evaluate \*\*out-of-process / helper-process crash isolation\*\* since Rust \`catch\_unwind\` cannot stop a C++ segfault.

\### Bucket E — Pre-\`v1.0.0\` Hardening \& Release Readiness

\- \[x\] \*\*Full \`.tnv\` \& \`.nk\` Round-Trip Audit:\*\* Verify every cartridge, animated curve, interpolation mode, Viewer state, and format setting saves and reloads cleanly with zero silent data loss or migration panics.

\- \[x\] \*\*Public \`.nk\` Learning Script \& Pixel-Diff Suite:\*\* Test parsing, wiring, rendering, and golden pixel-diff output against publicly available Nuke Non-Commercial learning/sample \`.nk\` scripts (no local Nuke install required).

\- \[x\] \*\*Large-Plate \& Multi-Layer EXR Stress Testing:\*\* Audit \`Read\` + \`DiskCache\` + \`MemoryGovernor\` on 4K plates and multi-layer scanline EXRs so RAM stays capped globally and bounding boxes never explode silently.

\- \[x\] \*\*Undo/Redo \& Nuke Keyboard Shortcuts Audit:\*\* Confirm every user action (\`Roto\` points, gizmos, curve keys, knobs, node/wire changes) supports predictable \`Ctrl+Z\` / \`Ctrl+Shift+Z\`, and verify 92–93% Nuke shortcut consistency.

\- \[ \] \*\*CLI / Headless Render Parity \& Packaging (open — Windows signing in Phase 16):\*\* Finish a \*\*full CLI/headless command parity audit\*\* against GUI rendering (every node, knob, colorspace, channel set, proxy/range option — beyond the \`Write\` colorspace/channel parity shipped in M37) and \*\*code-sign the Windows installer/binaries\*\*. \*Already active, not pending:\* \`.github/workflows/ci.yml\`, \`.github/workflows/release.yml\`, \`deny.toml\`, and Windows \`.exe\`/\`.zip\` + Linux \`.tar.gz\`/\`.AppImage\` installers.

\---

\## 6. Known Architectural Walls \& Traps ("Do Not Forget")

\| Wall / Trap \| What Goes Wrong If Ignored \| Prevention Rule \|

\| :--- \| :--- \| :--- \|

\| \*\*Optimistic Clean Save State\*\* \| UI clears \`is\_dirty\` before kernel finishes writing; a failed save tricks the user into thinking changes are safe. \| Clear \`is\_dirty\` only after confirmed \`ScriptSaved\`; stay dirty and surface error on write failure. \|

\| \*\*Count-Only Cache vs. Byte RAM Cap\*\* \| Enabling a real \`2.0 GiB\` GUI cap while \`Dag\` caches 64 heavy frames fills permits and causes allocation errors on the next node. \| Wire \`MemoryGovernor\` pressure directly into \`Dag\` cache eviction so old entries free permits automatically. \|

\| \*\*Proxy Scale Mismatch\*\* \| \`Blur\`/\`Defocus\` look 2× stronger at \`1:2\` proxy; \`CornerPin2D\`/\`Roto\` handles shift when switching back to \`1:1\`. \| Store \*\*all\*\* coordinates \& radii in full-res logical units; pass \`proxy\_scale\` to render ops only. \|

\| \*\*Mid-Drag Auto-Save \& Stale Locks\*\* \| Auto-saving mid-drag causes stutters/partial states; stale lock files trigger false crash popups on every launch. \| Auto-save only when idle + dirty via same-folder temp-file swap; delete recovery snapshot cleanly on normal exit; never overwrite the user's real \`.tnv\`. \|

\| \*\*Upstream Full-Tree Recompute\*\* \| Adjusting a fast downstream \`Grade\` re-runs heavy upstream \`Roto\`/\`Defocus\` nodes every frame. \| Keep upstream node caching intact and invalidate only downstream of edited nodes. \|

\| \*\*Bounding-Box Explosion\*\* \| Panning/scaling/warping far off-screen balloons canvas to 15k×15k, stalling every downstream node. \| Clamp runaway bounding boxes, preserve \`Uniform\` tile fast paths, and warn on abnormally large bboxes. \|

\| \*\*Partial Frame Corruption / Disk Full\*\* \| Canceling \`Write\` or running out of disk leaves corrupted frames or cryptic test failures. \| Write each frame to \`.tmp\` then rename; handle I/O errors cleanly per frame; clean sibling \`target/\` caches when disk gets tight. \|

\| \*\*Alpha / Premult Halos\*\* \| Dark fringes or white glowing edges appear around every \`Roto\` mask and \`ChromaKey\` cutout. \| Complete alpha/premult audit before shipping \`Roto\` and \`ChromaKey\`. \|

\| \*\*UI Thread Blocking \& Starvation\*\* \| Heavy disk/render ops on UI thread trigger \*"Not Responding"\*; continuous drags starve heavy renders. \| Keep UI strictly non-blocking, preserve kernel anti-starvation guard, and bump \`render\_epoch\` before \`Shutdown\`. \|

\| \*\*C++ OFX Segfaults \& OCIO Bloat\*\* \| A single buggy \`.ofx\` crashes the entire process (cannot be caught by \`catch\_unwind\`); mandatory C++ OCIO bloats builds and binary size. \| Ship Auto-Save before OFX, probe/blocklist plugins safely, design for process isolation, keep core color/LUTs pure Rust, make \`.ocio\` optional. \|

\---

\## 7. Living Parking Lot (New Discoveries \& Ideas)

\*Add bugs, user feedback, missing nodes, or improvements discovered during development here:\*

\- \*(2026-11-22)\* Set up \`.github/workflows/\` CI (fmt, clippy, test, headless checks) + \`deny.toml\` — now configured for testing branches.

\- \*(2026-11-22; resolved in Milestone 27)\* Annotate stale \`v0.4.0\` Known Limitations in \`CHANGELOG.md\` and align \`README.md\` limitations.

\- \*(2026-11-22; standing reminder through \`v1.0.0\`)\* Watch disk space across the 3 git worktrees (\`tanova\`, \`tanova-codex\`, \`tanova-kilo\`); each \`target/\` can reach ~22 GiB. Purge unused \`target/\` caches when disk gets tight — a full disk is the most common cause of phantom "corrupt EXR" and clippy failures.

\- \*(2026-11-26)* Optimize small-format Defocus/Blur border-tile spill (expanding 0..256 to -4..260 currently allocates 9 tiles / ~9.75 MiB instead of clipping or sparse-skipping empty border regions).

### Milestone 28 — Shared Viewer Overlay, `Ramp` Handles & Node Error UX

- [x] **Shared Viewer overlay module (`tanova-ui/src/overlay.rs`):** `OverlayViewport` reproduces the Viewer coordinate helpers proxy-safely so all 2D handles write full-resolution logical coordinates at 1:1/1:2/1:4 proxy; `OverlayState` with `is_dragging()` and `OverlayResponse { consumed_pointer, commands }`; `emit_2d_knob_command` preserves `[x, y, prev[2], prev[3]]` and auto-keys via `Batch([SetKnob, SetKnobCurve])`.

- [x] **Overlay handlers:** `Transform` (red X/green Y/crosshair/dashed box/smooth drag), `CornerPin2D` (orange quad + numbered handles clamped to `[-fw..=2*fw, -fh..=2*fh]`, auto-key) and new `Ramp` (`p0`/`p1` from effective `KnobValue::Color`, `Color32::from_rgb(100,200,255)` line 1.5 px, 7.0 px `"P0"`/`"P1"` handles highlighted on hover/drag, full-res logical coords, pan suppressed, `request_repaint`).

- [x] **Viewer backward compatibility:** `ViewerPanel::show` signature and `is_dragging_overlay()` unchanged; overlay runs strictly before pan/drag handling; `TanovaApp::fold_event` still protects `self.mirror` while `is_dragging_overlay()`.

- [x] **Exact-origin node error reporting:** `NodeErrorInfo { node, message, crashed }` and `KernelEvent::NodeErrors(Vec<NodeErrorInfo>)` emitted on every `render_viewer()` pass (empty vec clears), reporting the failing origin node (e.g. `Read #4` → `NodeId(4)`, never the Viewer `NodeId(3)`); panic/airbag tests green.

- [x] **`GraphMirror::node_errors`:** updated on `NodeErrors`, pruned on `RemoveNode`, cleared on `clear()`/`NewScript`/`ReplaceDag`.

- [x] **Canvas error badges:** 2.0 px `Color32::from_rgb(235,75,70)` border plus `"CRASH"`/`"ERR"` pill; `Order::Tooltip` hover area shows the truncated error reason even without timing data.

- [x] **Viewer error banner:** `ViewerPanel::active_error`, non-blocking dark-red banner pinned to the top interior edge of the Viewer viewport.

- [x] **Alpha & Premultiplication Audit (Milestone 28 Part 2):** `Blur` filters all four premultiplied channels while `Glow` keeps RGB-only bloom and base alpha; zero-highlight `Glow` `effect_only` routes through the mask-aware composite; `Grade`/`ColorCorrect`/`Saturation` use exact mix endpoints and never leak RGB at zero/non-finite alpha; `Merge2` Multiply keeps two super-blacks negative; `Unpremult` round-trips tiny signed alpha; missing-alpha planes are implicit `1.0` inside the bbox and `0.0` outside in `BlackOutside`; `Transform`/`Reformat`/`CornerPin2D`/downsample resolve each bilinear tap independently across the outer half-pixel strip; `uniform_mask_value` matches `mask_value`; Viewer banner text is vertically centered.

- [x] **Milestone 28 final commit:** live GUI verification passed on `v0.7.0-testing`; Alpha & Premultiplication audit fixes and centered Viewer error banner committed.

### Milestone 29 — Extensible Shape Data Model & Interactive `Roto`

- [x] **`tanova-render/src/roto.rs`:** `RotoPoint`, `RotoKeyframe`, `RotoShape`, `RotoDocument` data model; keyframe evaluation with smoothstep interpolation; `set_key`/`remove_key`/`has_key_at`/`keyframe_times`; zero-whitespace pure-ASCII TCL-safe `encode`/`decode`.
- [x] **`rasterize_roto_matte`:** 4x supersampled antialiased scanline rasterizer with even-odd fill, cubic Bezier flattening, separable Gaussian feathering, exterior-tile uniform fast path (0 governor bytes), uniform-tile collapse.
- [x] **`Roto` cartridge (`tanova-nodes/src/roto.rs`):** 1 optional input; `roto_data`/`output`/`feather`/`opacity`/`invert`/`format_width`/`format_height` knobs; wired composite onto upstream RGBA/alpha; standalone format generation with shared matte tiles across R/G/B/A.
- [x] **Interactive Viewer Bezier tool:** spline painting, vertex/tangent handles, close-on-vertex-0, add-point-on-empty-space, drag-to-reshape in full-res logical units, `Enter` close, `Backspace`/`Delete` remove vertex (node retained), auto-key at playhead frame.
- [x] **`Roto` properties:** `roto_data` hidden; `output` ComboBox, `opacity` slider, `feather` DragValue; Shape Controls bar.
- [x] **Canvas:** `Roto` in spawnable kinds; single-key `O` shortcut; pill hint updated.
- [x] **Timeline:** Roto shape keyframes appear as gold ticks.
- [x] **Docs:** `CHANGELOG.md` Milestone 29 entry; this `V1_BUCKET.md` section.

- [x] **Milestone 29 final commit:** live GUI verification passed on `v0.7.0-testing`; all Roto fixes and interactive tool verified (left uncommitted by design per directive).

### Milestone 30 — Linear ChromaKey Node & Source-Plate Eyedropper

- [x] **`tanova-render/src/chroma_key_raster.rs`:** linear color-difference `ChromaKey` engine with automatic Green/Blue/Red screen detection, halo-free screen-subtraction edge unmixing, fractional 2-pass separable morphological `dilate`/`erode`, seam-free 2-pass separable 3-sigma Gaussian `softness`, uniform-tile fast-skip and memory collapse (`1080p` ~30 ms `1:1` / ~14 ms `1:2` Proxy), and 5 diagnostic views (`final`, `status`, `alpha`, `despilled`, `source`). Post-softness `M` mask modes: `cut_inside` (default), `keep_inside`, `holdout` preserving source RGB.
- [x] **`ChromaKey` cartridge (`tanova-nodes/src/chroma_key.rs`):** teal `NodeCategory::Keyer` header across Classic/Slate/Midnight themes, right-side purple `M` mask pin on the canvas, `K` canvas shortcut (Nuke muscle memory), `screen_color`/`screen_gain`/`screen_balance`/`clip_black`/`clip_white`/`dilate`/`softness`/`despill`/`despill_bias`/`premultiply`/`view`/`mask_mode` knobs, and a `1080p` green-screen benchmark row in `tanova-cli --bench-1080p`.
- [x] **Properties Quick Controls:** `[Pick Screen]` toggle (cyan `[Picking... (Esc)]` highlight while active), `[Green]` preset (`[0.05, 0.70, 0.15, 1.0]`), `[Blue]` preset (`[0.05, 0.15, 0.70, 1.0]`), plus `ComboBox` dropdowns for `view` and `mask_mode`.
- [x] **Non-undoable source-plate Viewer eyedropper:** `[Pick Screen]` switches the Viewer to the ChromaKey's upstream `"in"` plate via `KernelMessage::SetViewerNode` (zero `UndoStack` entries, no dirty flag), live `3×3` scene-linear averaging at `1:1`/`1:2`/`1:4` Proxy with `frame_proxy_scale`-aware sampling, an sRGB preview swatch pill near the cursor, single-step `SetKnob` undo on click, and clean `Esc`/selection-change restoration of the prior Viewer target.
- [x] **Fixed `PropertiesPanel` `KnobValue::Color` swatch cross-knob bleed** and **RGB reset-to-zero on `A = 0.0` knobs** (e.g., `Grade` `offset`/`lift`/`blackpoint`) using per-node/knob widget IDs and 3-channel RGB color editing that preserves alpha and HDR values.
- [x] **Docs:** `CHANGELOG.md` Milestone 30 entry; this `V1_BUCKET.md` section.

### Milestone 47 — Configurable Roto & Masking Workflows, Feather Range & Inverted Matte Bounds

- [x] **`RotoWorkflowPreset` workspace preference:** `follow_theme` / `merge_branch` / `direct_mask_pin` persisted in `workspace_preferences.txt` and exposed in the Preferences modal (`Ctrl+,`), decoupled from studio theme so `.tnv` projects stay portable across themes and systems.
- [x] **`M` mask input ports:** exposed the `M` pin and port label on `ColorCorrect` and `Invert` in the node graph canvas for parity with the other mask-capable nodes.
- [x] **`Roto` `cutout` output & `combine` modes:** premultiplied `cutout` mode, `replace`/`add`/`subtract`/`intersect` matte combining, workflow-aware auto-wiring on spawn, and atomic `cutout -> alpha` promotion when chaining inline `Roto -> Roto`.
- [x] **`Roto` `feather` slider fix:** Properties range corrected to `0.0..=64.0` (matching the renderer clamp) with the shadowed `0.0..=4.0` branch removed.
- [x] **Inverted standalone `Roto` `outside_value`:** zero-overhead `ChannelPlane::outside_value` routed through `Merge2.A`, all 15 `M` mask ports, `Copy`, and CPU/GPU paths, keeping absent tiles inside `bbox` at `0.0`.
- [x] **Extreme-HDR overflow hardening:** overflow-safe `Average`/`Hypot`/`Geometric`, clamped separable blends, and exact IEEE-754 `is_finite` WGSL parity.

### Milestone 48 - Script, Clipboard & Recovery Integrity Hardening

- [x] **Full-state clipboard (`tanova-app/src/main.rs`, `tanova-kernel/src/dag.rs`):** `Ctrl+C` / `Ctrl+V` preserves animated curves (`SetKnobCurve`), `Group` inner TCL body and input arity (`SetGroupMetadata`), and deterministic collision-safe custom names in one atomic undoable batch.
- [x] **Transactional `Open`:** kernel replacement commits before active session mutation or recovery-snapshot deletion, and `parsed.viewer_target` is honored.
- [x] **Confirmed autosave:** `KernelEvent::AutoSaveFinished` generation tracking with 30 s failure backoff keeps `autosave_dirty` set on failure and preserves mid-save edits.
- [x] **Parser diagnostics:** `ParsedScript.warnings` for undefined `push $VAR`, downgraded `addUserKnob`, and ignored top-level commands; Group depth `64` / brace depth `128` limits; dry-run validation before DAG mutation; `script_integrity` suite.
- [x] **Cross-OS path protection:** `is_foreign_or_absolute_path` in `tanova-io` plus `tanova-kernel` `Save As` rebasing preserves foreign absolute paths; `ROADMAP.md` synchronized.

### Milestone 49 - Live Per-Frame Expressions, Linked Node Cloning & Save Overwrite Protection

- [x] **Pure TCL expression evaluator (`tanova-kernel/src/expr.rs`):** `sin`, `cos`, `tan`, `abs`, `floor`, `ceil`, `round`, `sqrt`, `min`, `max`, `pow`, `clamp`, `lerp`, `[frame]`, `[value Node.knob]`, and `[getenv VAR]` with cycle-safe per-frame resolution, cross-node cache invalidation, and CLI headless render parity.
- [x] **Properties expression editor and canvas badge:** inline `=` expression editing, live `KernelEvent::NodeErrors` reporting, and backward-compatible `.tnv` / `.nk` `{{expr}}` / `{{=text}}` round-trip.
- [x] **Linked node cloning:** `Alt+K` and context-menu cloning, `CLONE` badge, synchronized root parameter edits, `Unlink` value freeze, `tanova_clone $N<index>` serialization, and full clipboard round-trip with single-step undo.
- [x] **Save / Save As overwrite protection:** `"Replace Existing File?"` modal guards different existing `.tnv` / `.nk` destinations, Cancel/Escape returns to the Save modal untouched, Replace saves and runs any chained follow-up, directories report validation errors, and `Ctrl+S` on the active project stays prompt-free.

### Milestone 50 - Daily FX Nodes (Noise, Grain, HueShift, STMap) & Categorized Spawn Menus

- [x] **`Noise` cartridge:** deterministic SplitMix64 3D `fbm`/`turbulence`/`cellular` lattice noise with standalone project-format generation and inline masked overlay; `zoffset`, proxy-invariant `size`, `octaves`, `lacunarity`, `gain`, `gamma`; tint colors; `output` modes; `replace`/`Over` blending; port-1 `M` mask with `invert_mask`; per-row lattice precompute and uniform-color collapse.
- [x] **`Grain` cartridge:** deterministic zero-mean film/sensor grain with trademark-free presets (`custom`, `fine_100`, `medium_250`, `coarse_500`, `digital_sensor`); `animate`, proxy-scaled `size`; master + RGB intensities; `saturation`; luminance zone controls (`shadows`/`midtones`/`highlights`/`black_level`); `apply_only_through_alpha`; port-1 `M` mask; alpha gating and AOV preservation.
- [x] **`HueShift` cartridge:** HDR-safe and negative-gamut-safe HSV grading in linear RGBA; global (`all`) and selective (`target_hue` + `hue_width` wedge + `hue_softness` + `min_saturation`) modes; `unpremult`; port-1 `M` mask; direct per-tile hot loops.
- [x] **`STMap` cartridge:** 3-port UV remapper (`src`, `uv`, `M`); `rg`/`ba` channels; `flip_v`; `unpremult_uv`; all 5 `SampleFilter` modes; `black`/`clamp`/`repeat`/`mirror` edge modes; cached 4-channel `SrcSampler` tile lookups for interactive 1080p playback.
- [x] **Categorized spawn submenus:** category-grouped submenus (`I/O`, `Color`, `Merge`, `Filter`, `Transform`, `Viewer`, `Keyer`, `Util`, `All`) for canvas right-click `"Add node"` and top `"+ Add Node"` toolbar, derived from `spawnable_kinds(workflow)`.
- [x] **Hot-loop tile optimizations:** direct per-tile `TileBuffer` reads in `STMap`/`HueShift`/`Grain`; `Noise` per-row lattice precompute and uniform-color collapse; bit-for-bit pixel parity preserved.

### Milestone 51 - Text Vector Typography, Font Browser & Merge2 AOV Routing

- [x] **`Text` vector typography (`tanova-nodes/src/text.rs`):** `ab_glyph` TrueType/OpenType rendering with smooth antialiased coverage, proportional advances, upright multi-line layout, backing box, drop shadow, and masked inline compositing; `font` presets (`sans`, `serif`, `mono`, `bitmap`), project-relative `font_file`, unknown-preset fallback, `InvalidKnob` on missing or malformed fonts, bounded 16-entry parsed-font cache, font mtime/size cache salt, and preserved non-RGBA AOV planes.
- [x] **Crisp bitmap path and golden determinism:** embedded 5x7 bitmap font kept for deterministic golden/CLI output, crisp 1:1 glyph cells, and fallback when no system preset font exists.
- [x] **Properties and font browser (`tanova-ui/src/properties.rs`, `tanova-app/src/main.rs`):** Text `font`/`anchor`/`align`/`output` dropdowns, inspector float ranges and `Controls`/`Settings` tab placement, second-row `Browse...` button below `font_file`, and a `TrueType / OpenType font` modal with filtering, validation, relative paths, and undoable updates.
- [x] **`Merge2` `also_merge` AOV routing (`tanova-nodes/src/merge.rs`, `tanova-render/src/ops.rs`):** `none`/`all`/comma-list text knob with exact custom names, layer prefixes, and `depth`/`depth.Z`/`z` aliases; zero-copy `Arc` pass-through for disjoint planes, operation/mask/mix handling for shared planes, and `.nk` serialization of non-default values.

### Milestone 52 - Viewer Scopes & Viewer AOV Layer Selector

- [x] **Pure Viewer Scopes engine (`tanova-render/src/scopes.rs`):** stride-capped sampling (`<= 262,144` samples/frame) with O(1) uniform-tile fast paths for `Histogram` (256-bin RGB + Luma, linear/log), `Waveform` (`256x128` Luma IRE trace), `RgbParade` (`258x128` R/G/B columns), and `Vectorscope` (`256x256` Rec.709 Cb/Cr trace with neutral-center-excluded normalization, luminous hue reconstruction, and exact `R/Y/G/C/B/M` target projection), plus clipping (`Clip <0` / `Clip >1`) and mean luma readouts.
- [x] **Zero-idle-cost `ScopesPanel` (`tanova-ui/src/scope.rs`):** resizable left dock toggled from the top toolbar (`Scopes` next to `Props`), closed by default with zero startup cost, keyed by `(frame_epoch, raster_ptr, effective_layer, settings)` so idle repaints perform zero work, reusing `TextureHandle::set` on matching dimensions, and releasing all GPU textures and CPU buffers immediately on close (`release_resources()`). Supports `View LUT` sync or manual `Linear`/`sRGB`/`Rec.709` transfer, `Log` histogram, and trace `Gain` (`0.25..=4.0`).
- [x] **Viewer AOV layer selector (`tanova-ui/src/viewer.rs`):** automatic AOV layer discovery (`rgba`, `depth.Z`, grouped multi-channel custom layers like `spec`, standalone custom channels) shown in the Viewer toolbar whenever non-RGBA layers exist, feeding the active AOV layer through Viewer exposure/gamma/channel-solo, pixel probe HUD, and live Scopes analysis with safe RGBA fallback when switching to nodes without that layer.

### Milestone 53 - Compositor UX Parity & Viewer Accuracy

- [x] **Inline Auto-Splicing on Node Spawn (`tanova-ui/src/canvas.rs`, `tanova-app/src/main.rs`):** Extended automatic inline pipe-splicing from Dot/Blur to all main-trunk processing nodes (`input_port_count >= 1 && has_output_port`), connecting both `in` and `out` into the selected node's outgoing wire and shifting overlapping downstream nodes cleanly in one atomic Undo batch (while preserving CornerPin2D format stamping, BackdropNode wrapping, Roto workflows, and unconnected source spawning).
- [x] **Grade Single Master Slider, Vector R/G/B/A Split Toggle & channels Mode (`tanova-ui/src/properties.rs`, `tanova-nodes/src/grade.rs`, `tanova-render/src/ops.rs`, `tanova-render/src/shader.rs`, `tanova-render/src/lib.rs`):** Added `GradeChannels` (`rgb` default, `rgba`, `alpha`) across CPU and `GRADE_WGSL` (packed in `GradeParams.flags[3]` with zero buffer-size change) and exposed `Grade.channels` on the Settings tab with backward-compatible `.tnv`/`.nk` serialization. Collapsed Grade's 7 uniform grading knobs (`blackpoint`, `whitepoint`, `lift`, `gain`, `multiply`, `offset`, `gamma`) by default into a single linked master slider for neutral exposure adjustments without color shift, paired with a framed 18x18 pure-vector R/G/B/A 4-bar icon button right after the swatch to unfold/collapse per-channel R G B A controls (auto-unfolding when RGB channels differ).
- [x] **Opaque RGB Default Viewer vs RGBA Checkerboard Mode (`tanova-render/src/tile.rs`, `tanova-ui/src/viewer.rs`, `tanova-app/src/main.rs`):** Added `ViewerChannel::Rgb` as the new default Viewer mode (opaque alpha 255 over solid dark background) so un-premultiplied Keyer alpha channels no longer bleed checkerboard through dark image regions before Premult is applied. Kept RGBA checkerboard transparency inspection right beside RGB RGBA R G B A in both 1V and 2V toolbars, with R/G/B/A solo hotkeys toggling back to RGB.

### Milestone 54 - Dope Sheet Tab, Roto Key Visibility & Weighted Cubic Bezier Handles

- [x] **Weighted Cubic Bezier Curve Math & TCL Round-Trip (`tanova-kernel/src/types.rs`, `tanova-parse/src/curve.rs`, `tanova-ui/src/curve_editor.rs`):** Optional `in_weight` / `out_weight` (`0.01..=0.98`, default unweighted Hermite `1/3`), safeguarded Newton-Raphson + bisection weighted cubic Bezier evaluation keeping unweighted curves bit-identical, lossless `u<in_weight>` / `v<out_weight>` TCL round-trip tokens, draggable weighted tangent handles with `WIn`/`WOut` telemetry, and `Auto (Z)` weight reset.
- [x] **Interactive `Dope Sheet` Tab & Roto Key Visibility (`tanova-ui/src/dope_sheet.rs`, `tanova-ui/src/lib.rs`, `tanova-render/src/roto.rs`, `tanova-kernel/src/bus.rs`, `tanova-app/src/main.rs`):** Three-tab bottom dock (`Node Graph` | `Curve Editor` | `Dope Sheet`), numeric and animated `Roto` track grid with reload-stable ordering, `All`/`Selected` filtering, `All Keys` summary row, ruler scrubbing, zoom/pan/`Fit (F)`, selected diamond/row highlights, track-label selection, marquee + `Shift` multi-select, summary/track key sliding, range-bracket stretch/scale, safe Roto key deletion preserving remaining keys and geometry, and coalesced `KernelMessage::PreviewKnob` live previews with one atomic `UndoableCommand::Batch` commit on release.
- [x] **Tests:** Focused Dope Sheet and Curve Editor tests plus all 8 verification gates green (fmt, both clippy passes, targeted render tests, serial workspace tests, CLI and app headless checks, release build).

### Milestone 55 - Batched GPU Tile Dispatches, TileStorage::GpuResident & Expanded ROI / Smart Fit

- [x] **Batched GPU Tile Dispatches (`tanova-render/src/{shader.rs,ops.rs}`, `tanova-nodes/src/{blur.rs,glow.rs,transform.rs}`):** Batched `Grade`, `Merge2`, `Blur`, `Glow`, and bilinear `Transform` dense tiles into single `CommandEncoder` / `queue.submit` / staging readback chunks respecting device buffer/binding alignment and limits, preserving uniform fast paths, CPU fallback, and exact parity.
- [x] **`TileStorage::GpuResident` Zero-Readback Chaining (`tanova-render/src/{tile.rs,shader.rs,ops.rs,lib.rs}`):** Added `GpuResidentRgba` (erased behind an internal `Send + Sync` backend trait) with `OnceLock` lazy CPU readback and `MemoryGovernor` permit accounting, keeping chained `Grade` and `Merge2` tiles resident on GPU with zero intermediate CPU roundtrips.
- [x] **Expanded ROI Culling, Smart `Fit` & 4K Viewer Smoothness (`tanova-nodes/src/{color_correct.rs,constant.rs,checkerboard.rs}`, `tanova-kernel/src/bus.rs`, `tanova-ui/src/viewer.rs`, `tanova-app/src/main.rs`):** Expanded `ViewportRoi` culling to `ColorCorrect` and `Constant`, added a 75% Smart `Fit` area threshold, stamped authoritative `FrameNotification.viewport_roi` for both `1V` and `2V` progressive partial-ROI texture uploads, added pre-paint pan/zoom navigation, `Nearest` mag / `Linear` min texture filtering, throttled in-flight-safe live pan ROI dispatch, parallel row-template `CheckerBoard2`, and parallel direct-slice `ColorCorrect` with `gamma == 1.0` `powf` bypass.
- [x] **UI Polish (`tanova-ui/src/{canvas.rs,viewer.rs}`):** Added interactive `StickyNote` corner/edge resize handles (`bdwidth`/`bdheight`) with UTF-8 line wrapping and fixed compact `2V` Viewer toolbar `[Bind]` wrapping at `475 px`.
- [x] **Tests:** All 7 local verification gates and release Live GUI verification passed (fmt, both clippy passes, serial workspace tests, CLI and app headless checks, release build).

---

## 8. Current Shipped Baseline (`v0.8.0` + Post-Release Branding on `main`)

**`v0.8.0` — SHIPPED 2026-12-08** (tag `v0.8.0` → commit `5f56e0f`, Milestones 37–40):

- **Tests:** `573` workspace tests green, including the 4-thread concurrent `GpuComputeEngine` stress gate and the full 32-node `.tnv`/`.nk` round-trip suite.
- **Safety:** `0` production `.unwrap()` / `.expect()` / `panic!()` / `unreachable!()` / `todo!()` calls across all eight workspace crates; the worker-thread panic airbag converts render panics into `NodeError::Panic` instead of aborting the kernel.
- **Nodes:** `32` artist-facing nodes with CPU/GPU parity, HDR numerical-safety coverage, and golden `.nk` pixel-diff regression tests.
- **Packaging:** cross-platform Windows (`.exe` installer + `.zip`) and Linux (`.tar.gz` + `.AppImage`) installers; `.github/workflows/ci.yml`, `.github/workflows/release.yml`, and `deny.toml` are all active.
- **Depth:** 28-op `Merge2`, 5 spatial filters, multi-layer EXR AOV import, `Roto` holes + shutter motion blur, Viewer linear/display pixel HUD with `BBox`/`ROI` overlays, and the expanded Nuke shortcut pass.

**Post-`v0.8.0` work already on `main` — queued to ship in `v0.8.5` (Phase 13):**

- [x] **Branding Refresh (`785f87a`):** Updated the Tanova app icon and added light/dark README wordmarks.
- [x] **Theme-Aware README (`3122738`):** GitHub theme fragments (`<picture>` + `prefers-color-scheme`) so the wordmark follows the reader's GitHub theme.
- [x] **CI Determinism (`dc72789`):** Deterministic ChromaKey screen-picker test plus a dedicated Windows CI job.

### 4K / 8K Readiness Status

- **Formats:** `3840x2160` (4K) and up to `8192x8192` (8K) are already supported — every format knob clamps to `1..=8192` and all imaging is `256x256` tile-based, so no code path assumes 1080p.
- **Verified:** `stress_4k_multi_layer_exr_round_trip_and_governor_cap` passes (Milestone 38) — 4K multi-layer EXR import, render, and `MemoryGovernor` capping.
- **Interactive:** `1:2` / `1:4` Proxy keeps 4K scrubbing usable on the 16 GiB reference laptop.
- **Remaining 4K gaps:** `DiskCache` byte-budget eviction (§9) and batched GPU tile dispatch with `TileStorage::GpuResident` (§9). Both must land before we can claim 4K/8K readiness at `v1.0.0`.

### Pre-`v0.8.0` Polish Verification (audited from `git log 5399840..HEAD`)

All six pre-`v0.8.0` polish items landed before the tag; **none** carry over as open work.

- [x] **Wall-clock FPS-paced playback (`timeline.fps`)** — `c0e4ab0`: playback follows `timeline.fps` (24 fps default), catch-up capped at two frames per tick, clock reset on pause/scrub/step.
- [x] **Curve Editor multi-curve overlay** — `c0e4ab0`: every other animated curve on the selected node draws as a semi-transparent reference; clicking one activates its keys and tangent handles.
- [x] **Paste/duplicate auto-expanding `BackdropNode`** — `c0e4ab0`: the smallest enclosing backdrop expands with standard padding; one Undo restores the pasted nodes and previous bounds.
- [x] **`Save As` relative media path rebasing** — `d364eb5`: relative `Read` / `Write` / `CubeLUT` paths rebase to the new folder while preserving `%04d` and `####` tokens.
- [x] **External `.cube` LUT `(mtime, len)` invalidation** — `d364eb5`: the DAG cache key includes file length and modification time, so an edited LUT reloads on the next pull without `Purge`.
- [x] **Sequence render resume EXR header validation** — `d364eb5`: `skip_existing` validates header, chunk offsets, and the final compressed chunk; empty, corrupt, or truncated frames re-render.

---

## 9. Pre-v1.0 Stability Issues & Latent Bugs (Must Fix Before `v1.0.0`)

Verified correctness and reliability defects — not feature requests. Every item is `[ ]` and blocks `v1.0.0`.

- [x] **`DiskCache` 4K Byte-Budget Eviction (`tanova-io/src/disk.rs`):** Replace/augment the fixed 32-frame count cap with byte-budget / `MemoryGovernor`-headroom eviction plus retry-after-evict on `MemoryExceeded`. Scrubbing 16+ dense 4K EXRs (~135 MiB+ each) currently exceeds the 2.0 GiB cap and marks frames permanently `Failed`.
- [x] **Transient `DiskCache::Failed` Recovery & `[Reload]` Button (`tanova-io/src/disk.rs`, `tanova-ui/src/properties.rs`, `tanova-nodes/src/{read.rs,cube_lut.rs}`):** Add a Nuke-style `[Reload]` button on `Read` and `CubeLUT` that evicts only that node's cached path(s) and re-pulls, plus mtime/cooldown retry on failed disk/NAS frames so a briefly-unmounted share does not require a restart.
- [x] **True Atomic Windows File Replacement (`tanova-kernel/src/bus.rs`, `tanova-io/src/{exr.rs,recent.rs}`):** Replace the two-step Windows `remove_file` + `rename` window (vulnerable to a crash or antivirus lock between the calls) with atomic Windows replacement (`MoveFileExW` / `ReplaceFileW` via the existing `windows-sys` dependency, or a safe `.bak` swap fallback).
- [x] **Multi-Part EXR Layers & Overscan Preservation (`tanova-io/src/exr.rs`):** Upgrade `load_exr` from `read_first_flat_layer_from_file` to `read_all_flat_layers_from_file` (importing Parts 1..N as `Channel::Custom("layer.channel")`) and add optional `dataWindow` overscan preservation beyond `displayWindow` so plate margins survive a round trip.
- [x] **Batched GPU Tile Dispatches & `TileStorage::GpuResident` (`tanova-render/src/{shader.rs,tile.rs}`, `tanova-kernel/src/bus.rs`):** Batch multiple tiles per `CommandEncoder` / `queue.submit` / readback and introduce `TileStorage::GpuResident(Arc<wgpu::Buffer>)` for chained GPU nodes (`Grade` -> `Merge2` -> `Blur` -> `Transform`) to eliminate per-tile `device.poll` stalls and integrated-GPU queue contention. Shipped batched `Grade`/`Merge2`/`Blur`/`Glow`/`Transform` dispatches plus `GpuResident` `Grade`/`Merge2` chaining; spatial node GPU-resident chaining remains a future optimization (Milestone 55).
- [x] **`.nk` Omitted-`inputs` Port Widths & `Group` Preservation (`tanova-parse/src/nk_stack.rs`, `tanova-kernel/src/dag.rs`):** Derive omitted `inputs` defaults from cartridge metadata (fixing multi-input nodes such as `Merge2` and masked filters whose omitted `inputs` resolve to the wrong port width) and preserve opaque raw `Group { ... }` TCL blocks non-destructively until the full sub-graph UI lands.

---

## 10. Remaining Technical Limitations Tracker (Pre-`v1.0.0` Audit List)

Every limitation audited at `v0.8.0`. Each must be either resolved or explicitly signed off before `v1.0.0`.

- [ ] **Windows Code Signing:** Sign the Windows `.exe` installer and shipped binaries to eliminate Windows SmartScreen unknown-publisher warnings.
- [x] **GPU Acceleration for `Defocus` & Higher-Order Spatial Filters:** Added `DEFOCUS_WGSL` and `TRANSFORM_WGSL` GPU paths for `Defocus` and all 5 `SampleFilter` modes (`impulse`, `bilinear`, `cubic`, `mitchell`, `lanczos4`) on `Transform` / `CornerPin2D` with CPU parity, lazy readback, and horizon-aware fallback (Milestone 56).
- [x] **`Merge2` Multi-Layer Channel Routing (`also_merge`):** Added the `none`/`all`/comma-list `also_merge` knob with exact custom names, layer prefixes, and `depth`/`depth.Z`/`z` aliases; disjoint planes pass through by `Arc` clone and shared planes respect operation/mask/mix (Milestone 51).
- [x] **Weighted Cubic Bezier Curve Handles & Roto Curve Visibility:** Support independent horizontal Bezier handle weights (beyond slope-driven Hermite tangents) and surface Roto `[+Key Shape]` keyframe timing cleanly in the Dope Sheet / animation view.
- [x] **Byte-Budgeted `PlaybackRamCache`:** Added an exact per-entry byte budget with `cached_bytes` accounting, LRU byte eviction, oversized single-frame skip protection, and synchronized `PlaybackCacheUpdated` timeline updates (beyond the 128-frame cap + 70% headroom rule).
- [x] **Expanded ROI Culling & Smart `Fit`:** Expanded `ViewportRoi` culling to `ColorCorrect` and `Constant`, added a 75% Smart `Fit` area threshold, and added progressive partial-ROI uploads for `1V` and `2V` with pre-paint pan/zoom navigation (Milestone 55).
- [ ] **Multi-Threaded DAG Branch Evaluation (`Dag::pull`):** Evaluate independent upstream branches (e.g. `Merge2` `A` and `B`) concurrently across CPU cores instead of serially.
- [x] **Native Windows Disk-Space Preflight:** Added a zero-`unsafe` `powershell` (`Get-PSDrive` + `CREATE_NO_WINDOW`) free-space query with cross-platform drive-letter/output parsing tests and the advisory `Ok(None)` fallback contract beyond the Unix `df -kP` query.
- [x] **Cooperative Mid-Encode Cancel:** Added cooperative mid-encode cancellation across scanline gathering, `f16` conversion chunks, `CancellableSeekWriter` write/flush/seek calls, and still exports, with RAII temp-file cleanup so cancelled writes never leave `.tmp` or partial destination files (Milestone 56).
- [x] **Fast Debug `perf_parity` Suite:** Optimized `CornerPin2D` partial-tile edge handling and filter hot loops in `tanova-render/src/ops.rs`, cutting debug `perf_parity` runtime by ~45% (~6.92 s -> ~4.81 s post-merge) with identical pixel accuracy.

*Intentional by design, not bugs: unsaved `Untitled.tnv` projects store absolute media paths; media more than two parent directories above the project, or on another Windows drive, remains absolute by design.*

---

## 11. Bucket F — Daily VFX Artist Must-Haves (Required for `v1.0.0`)

Earlier buckets were architecture-first. These are the tools and workspace controls a working Nuke / freelance compositor reaches for every single day. Without them Tanova is a strong renderer, not a daily driver.

### F1 — Still-Image, EXR Options & Review-Video I/O

- [x] **Standard still image read/write (PNG, 16-bit PNG, JPEG, TIFF)** in `tanova-io` using the existing `image` v0.25 dependency already present in `Cargo.lock` (no new dependency needed).
- [x] **`Write` EXR bit-depth & compression knobs:** `f16` half-float vs `f32`, plus ZIP / PIZ / DWAA / RLE compression selection, serialized in TCL.
- [ ] **Optional review video import/export** (`.mp4`, `.mov`, ProRes) via an optional FFmpeg CLI bridge or an optional `tanova-io` backend, without bloating the core binary or forcing FFmpeg on every build.

### F2 — Essential Daily Compositing Nodes

- [x] **`Copy`** — 2-input channel copy (e.g. copy `Roto` / keyed alpha from `A` onto RGB `B`).
- [x] **Standalone `Erode` / `Dilate`** — Filter / Box / Blur matte choke and expand, independent of `ChromaKey`.
- [x] **`Keyer`** — Luminance / Saturation / RGB channel keyer for skies, fire, and luma mattes.
- [x] **`EdgeBlur`** — alpha-edge softening and edge extension into live-action plates.
- [x] **`Grain` & procedural `Noise`** — film-grain matching and organic mask breakup (Milestone 50).
- [x] **`HueCorrect` / `HueShift` (or `ColorLookup`)** — selective hue/saturation grading and spill control (Milestone 50).
- [x] **`STMap`** — 2-input UV warp for lens undistort/redistort workflows (Milestone 50).
- [x] **`Text`** (review slates & frame burn-in) with smooth `ab_glyph` TrueType/OpenType vector typography, `sans`/`serif`/`mono`/`bitmap` font presets, project-relative `font_file` and in-app font browser, bounded 16-entry font cache, and crisp 5x7 bitmap fallback (Milestone 51).
- [x] **`StickyNote` / `NoOp`** (script annotation & rig controllers) with wire-free note cards, 6-color palette, `note_font_size` (9..=36), zero-copy `NoOp` passthrough, and lossless `.tnv`/`.nk` escaping.
- [x] **Basic `RotoPaint`** - clone / paint strokes for wire, tracking-marker, and rig removal. Shipped the 46th built-in `RotoPaint` cartridge (Milestone 58) with pure-Rust CPU tile-aware/governor-capped rasterization, `Brush`/`Clone`/`Reveal`/`Eraser` tools, single-frame/all-frames/frame-range lifetimes, and Viewer overlay plus Properties stroke management. Stylus pressure/tilt, smear/blur/dodge/burn brushes, animated stroke transforms, onion-skinning, per-stroke blend modes, stroke reordering/groups, and WGSL compute-shader rasterization are not included.

### F3 — Daily Workspace, Pipeline & Viewer Controls

- [x] **Project Settings Panel (`S` key)** persisted in `Root { ... }` (Project Format 1080p/4K/custom, Frame Range, FPS), replacing the hardcoded `256x256` startup defaults.
- [x] **Viewer A/B Split-Screen Wipe (`W` key)** between Viewer Slot 1 and Slot 2.
- [x] **Node Renaming (`N` key)** plus custom node names across Canvas cards, Properties, Viewer, and Render pickers.
- [x] **Node Cloning (`Alt+K`)** with shared parameter links.
- [x] **Live Per-Frame Knob Expressions (`=` key)** wiring `tanova-parse/src/expr_tcl.rs` into `Dag::pull` so expressions re-evaluate every frame.
- [x] **Node Graph Auto-Align (`L` key)** — topological layered alignment (canvas-scoped, isolated from Curve Editor `L`) plus an `[Align]` toolbar button, applied as one undoable batch.
- [x] **Multi-Card Pinned Properties Inspector** — collapsible/pinned stacked bin, 2-row headers, canvas double-click re-open (Milestone 46).
- [x] **Viewer Scopes** - Histogram, Waveform, RGB Parade, and Vectorscope, plus the Viewer AOV layer selector (Milestone 52).
- [ ] **`Group` / Gizmo Sub-Graphs** — create, enter, expose user knobs, and save/load reusable sub-graphs.
- [x] **Dope Sheet Tab** — keyframe timing bar alongside the Curve Editor, surfacing both numeric `K` keys and `Roto` shape keys.
- [x] **Dual Side-by-Side Viewer Panels (`Viewer 1 | Viewer 2`)** — simultaneous dual Viewer panes (Nuke/Natron workflow) with independent channels (`RGB`/`Alpha`), zoom/pan, and active slot bindings (Milestone 46).
- [x] **Properties Panel UI/UX Overhaul** — full-height collapsible right rail + `Props`/`Ctrl+I`, persistent `WorkspacePreferences` + `Ctrl+,` modal, trademark-free `Stack`/`Focus` switcher, 1-row vector-icon headers, `Single Active + Pinned`, `Controls | Settings` sub-tabs, and responsive narrow-to-wide knob layout (Milestone 46B).
- [x] **Configurable Roto & Masking Workflows** — `RotoWorkflowPreset` (`Follow Theme` / `Merge Branch` / `Direct Mask Pin`) in `WorkspacePreferences`, `M` mask ports on `ColorCorrect`/`Invert`, `Roto` `cutout` output + `combine` modes with workflow-aware auto-wiring, `feather` `0.0..=64.0` slider fix, and inverted standalone `Roto` `outside_value` bounds across `Merge2.A`, all 15 `M` ports, `Copy`, and CPU/GPU paths (Milestone 47).

---

## 12. Rolling Pre-`v1.0.0` Phase Map (`v0.8.7` → `v1.0.0`)

Flexible by design — re-slice at each phase kickoff — but every `[ ]` item above has a home here so nothing is orphaned.

- **Phase 13 (`v0.8.5` — Stability, 4K Hardening, Daily I/O & Core Workspace):** `DiskCache` 4K byte-budget eviction + `[Reload]` recovery, true atomic Windows file replacement, multi-part EXR + overscan preservation, PNG/JPEG/TIFF still I/O + EXR `f16`/ZIP/PIZ/DWAA knobs, Project Settings (`S` / `Root`), Node Rename (`N`), Viewer A/B Wipe (`W`), and the essential daily nodes (`Copy`, `Erode`/`Dilate`, `Keyer`, `EdgeBlur`). Milestone 45 adds `PlaybackRamCache` byte budgeting, Windows disk-space preflight, `Auto-Align (L)`, `StickyNote`/`NoOp`, and the `perf_parity` speedup; Milestone 46 adds dual side-by-side Viewers and the Properties panel UI/UX overhaul.
- **Phase 14 (`v0.9.0` — Daily FX Depth, Live Expressions & Animation Tools):** `Grain`/`Noise`, `HueCorrect`/`HueShift`, `STMap`, `Text` + `StickyNote`/`NoOp`, basic `RotoPaint`, live per-frame TCL expressions (`=`), Node Cloning (`Alt+K`), Multi-Card Pinned Properties, Auto-Align (`L`), Dope Sheet tab, Viewer Scopes, `Group`/Gizmo sub-graphs, and weighted cubic Bezier handles + Roto curve visibility.
- **Phase 15 (`v0.9.5` - GPU Residency, Extensibility & Ecosystem):** Batched GPU tile dispatches + `TileStorage::GpuResident` + `DEFOCUS_WGSL` + GPU higher-order filters + `Merge2` `also_merge` + parallel DAG branch evaluation; expanded ROI culling, smart `Fit`, and byte-budgeted `PlaybackRamCache`; Extensible Node Data Model; 2D `Tracker` shipped in Milestone 57 (planar/extended tracking and expression knob linking remain optional future work); optional external `.ocio`; out-of-process sandboxed OpenFX (`.ofx`) discovery probe + thin C-ABI host.
- **Phase 16 (`v1.0.0` — Release Hardening & Polish):** Optional review-video bridge (`.mp4`/`.mov`/ProRes), full CLI/headless parity audit, Windows code signing, cross-platform disk preflight + cooperative mid-encode cancel, `perf_parity` debug-runtime fix, final `.tnv`/`.nk` round-trip and 4K/8K stress sign-off, and the `v1.0.0` launch.

