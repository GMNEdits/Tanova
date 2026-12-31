//! The kernel message bus, undo history, and background worker.
//!
//! The UI never mutates the graph directly. It sends [`KernelMessage`]s over
//! one channel and receives [`KernelEvent`]s over another, so the microkernel
//! can live on its own thread while the UI stays stateless.

use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead as _, Read as _, Seek as _, SeekFrom, Write as _};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, SendError, Sender, unbounded};

use crate::command::{EdgeSnapshot, GroupMetadata, GroupSource};
use crate::dag::{Dag, OpHash, ProjectSettings};
use crate::governor::{MemoryGovernor, RenderEpoch};
use crate::knobs::{KnobTable, KnobValue};
use crate::registry::find_cartridge;
use crate::types::{
    AnimationCurve, ClipOutputToFormat, EvalContext, InterpMode, NodeError, Packet, ProjectDir,
    ProxyScale, RenderForExport, Time, ViewportRoi,
};

/// Identifies a node instance in the graph.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeId(pub u64);

/// Identifies one input or output port on a node.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PortId(pub u16);

/// A callback registered by the UI (e.g. `tanova-app`) that exports a single
/// evaluated frame to disk. Kept in `tanova-kernel` so the kernel thread can
/// invoke it without depending on `tanova-io` or `tanova-render`.
pub type FrameExporterFn = std::sync::Arc<
    dyn Fn(&Packet, &KnobTable, f64) -> Result<std::path::PathBuf, NodeError> + Send + Sync,
>;

/// Wraps [`FrameExporterFn`] so it can be stored in `EvalContext`'s `TypeMap`
/// (which requires `Clone + Send + Sync`).
#[derive(Clone)]
pub struct FrameExporter(pub FrameExporterFn);

/// Resolves the destination the exporter would write for a given frame.
pub type FramePathResolverFn = Arc<dyn Fn(&KnobTable, f64) -> PathBuf + Send + Sync>;

/// Optional export context hook for checking whether a frame already exists.
#[derive(Clone)]
pub struct FramePathResolver(pub FramePathResolverFn);

/// Exports a frame using the Write job's snapshotted render context.
pub type ContextFrameExporterFn =
    Arc<dyn Fn(&Packet, &KnobTable, &EvalContext, f64) -> Result<PathBuf, NodeError> + Send + Sync>;

#[derive(Clone)]
pub struct ContextFrameExporter(pub ContextFrameExporterFn);

/// Resolves a frame's output path using the Write job's render context.
pub type ContextFramePathResolverFn =
    Arc<dyn Fn(&KnobTable, &EvalContext, f64) -> PathBuf + Send + Sync>;

#[derive(Clone)]
pub struct ContextFramePathResolver(pub ContextFramePathResolverFn);

/// Checks a candidate resume file without decoding its pixels.
#[derive(Clone)]
pub struct ExrHeaderValidator(pub Arc<dyn Fn(&Path) -> bool + Send + Sync>);

/// Direction and range shape for a background tracking job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TrackDirection {
    /// Track from `start_frame` to `end_frame` in ascending order.
    Forward,
    /// Track from `start_frame` to `end_frame` in descending order.
    Backward,
    /// Track exactly one frame after `start_frame`.
    StepForward,
    /// Track exactly one frame before `start_frame`.
    StepBackward,
}

/// Per-track patch matching request passed to the injected tracker callback.
#[derive(Debug, Clone, PartialEq)]
pub struct TrackPatchJobSpec {
    /// Tracker node owning the track.
    pub node: NodeId,
    /// One-based track index (`1..=4`).
    pub track: usize,
    /// Frame being matched.
    pub frame: i64,
    /// Pattern update mode (`keyframe` or `every_frame`).
    pub pattern_mode: String,
    /// Reference patch center in logical pixels.
    pub reference_position: [f32; 2],
    /// Initial guess for the matched patch center in logical pixels.
    pub initial_guess: [f32; 2],
    /// Pattern half extents in logical pixels.
    pub pattern_half_size: [f32; 2],
    /// Search half extents in logical pixels.
    pub search_half_size: [f32; 2],
    /// Scalar channel name (`luminance`, `red`, `green`, `blue`).
    pub channel: String,
    /// Minimum ZNCC confidence.
    pub min_confidence: f32,
    /// Proxy scale the rasters were pulled at.
    pub proxy_scale: f32,
}

/// Result returned by the injected tracker callback.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrackPatchJobMatch {
    /// Matched patch center in logical pixels.
    pub position: [f32; 2],
    /// ZNCC confidence clamped to `0.0..=1.0`.
    pub confidence: f32,
    /// `true` when the match is flat, ambiguous, or below the threshold.
    pub low_confidence: bool,
}

/// Callback registered by the host (e.g. `tanova-app`) that matches one patch
/// between a reference packet and a target packet.
pub type PatchTrackerFn = Arc<
    dyn Fn(&Packet, &Packet, &TrackPatchJobSpec) -> Result<TrackPatchJobMatch, NodeError>
        + Send
        + Sync,
>;

/// Wraps [`PatchTrackerFn`] for storage in [`EvalContext`]'s type map.
#[derive(Clone)]
pub struct PatchTracker(pub PatchTrackerFn);

impl EvalContext {
    /// Convenience builder hook mirroring `ContextFrameExporter`: installs a
    /// patch tracker callback into the evaluation context and returns it.
    pub fn with_patch_tracker(mut self, tracker: PatchTrackerFn) -> Self {
        self.insert(PatchTracker(tracker));
        self
    }
}

/// Installs a patch tracker callback into an existing evaluation context.
pub fn with_patch_tracker(context: &mut EvalContext, tracker: PatchTrackerFn) {
    context.insert(PatchTracker(tracker));
}

/// Monotonic counter keeping temp-file names unique within one process.
static ATOMIC_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Upgrades a schema-1 autosave filename (`autosave.tnv` or `autosave_v1_*.tnv`)
/// to an isolated schema-2 slot whenever the serialized DAG requires schema 2+,
/// avoiding clobbering any pre-existing unowned `autosave_v2.tnv`.
fn authoritative_autosave_path(
    requested: std::path::PathBuf,
    serialized_tcl: &str,
) -> std::path::PathBuf {
    let schema_is_v1 = serialized_tcl
        .lines()
        .take(4)
        .any(|line| line.trim() == "# tanova_schema 1");
    if schema_is_v1 {
        return requested;
    }
    let Some(file_name) = requested.file_name().and_then(|name| name.to_str()) else {
        return requested;
    };
    let is_v1_slot = file_name == "autosave.tnv"
        || (file_name.starts_with("autosave_v1_") && file_name.ends_with(".tnv"));
    if !is_v1_slot {
        return requested;
    }
    let parent = requested
        .parent()
        .unwrap_or_else(|| std::path::Path::new(""));
    if file_name == "autosave.tnv" {
        let canonical_v2 = parent.join("autosave_v2.tnv");
        if !canonical_v2.exists() {
            return canonical_v2;
        }
    } else {
        let mapped = parent.join(file_name.replacen("autosave_v1_", "autosave_v2_", 1));
        if !mapped.exists() {
            return mapped;
        }
    }
    let pid = std::process::id();
    let candidate = parent.join(format!("autosave_v2_{pid}.tnv"));
    if !candidate.exists() {
        return candidate;
    }
    for suffix in 1u32..=10_000 {
        let next = parent.join(format!("autosave_v2_{pid}_{suffix}.tnv"));
        if !next.exists() {
            return next;
        }
    }
    candidate
}

/// Writes `contents` to `path` atomically, using only the standard library.
///
/// The bytes go to a unique hidden temp file **in the same directory** as the
/// destination, are flushed and `fsync`ed, and only then renamed over `path`.
/// Same-directory placement matters: renaming across filesystems fails with
/// `EXDEV` on Linux, which would break a `/tmp`-based temp file for a project
/// stored on another mount.
///
/// If any step fails the temp file is removed best-effort, so no orphaned
/// `.tanova-tmp-*` files are left behind and the previous `path` contents
/// survive untouched.
pub fn atomic_write_string(path: &std::path::Path, contents: &str) -> std::io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }

    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("tanova-project");
    let counter = ATOMIC_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(".{file_name}.tanova-tmp-{}-{counter}", std::process::id());
    let tmp_path = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp_name),
        _ => std::path::PathBuf::from(tmp_name),
    };

    let result = (|| -> std::io::Result<()> {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        file.write_all(contents.as_bytes())?;
        file.flush()?;
        file.sync_all()?;
        // Drop the handle before renaming: Windows refuses to rename an open
        // file, and closing first is correct everywhere.
        drop(file);
        std::fs::rename(&tmp_path, path)
    })();

    if result.is_err() {
        let _ = std::fs::remove_file(&tmp_path);
    }
    result
}

/// Inserts `# tanova_recovery_source <path>` right after the schema line.
///
/// The path is flattened to a single line (`\r`/`\n` stripped) so a hostile or
/// accidental newline can never inject extra TCL commands into the snapshot.
fn tcl_with_recovery_metadata(tcl: &str, source: Option<&std::path::Path>) -> String {
    let mut header = String::from("# tanova_recovery_snapshot 1\n");
    if let Some(source) = source {
        let sanitized: String = source
            .to_string_lossy()
            .chars()
            .filter(|character| *character != '\r' && *character != '\n')
            .collect();
        header.push_str(&format!("# tanova_recovery_source {sanitized}\n"));
    }
    let recovery_line = header;
    // Insert the recovery source line immediately after whichever schema
    // header is present (`# tanova_schema 1` or `# tanova_schema 2`), so it
    // is never stripped, duplicated, or placed before the schema marker.
    if let Some(pos) = tcl.find("# tanova_schema ") {
        let end_of_line = tcl[pos..]
            .find('\n')
            .map(|n| pos + n + 1)
            .unwrap_or(tcl.len());
        let mut out = String::with_capacity(tcl.len() + recovery_line.len());
        out.push_str(&tcl[..end_of_line]);
        out.push_str(&recovery_line);
        out.push_str(&tcl[end_of_line..]);
        return out;
    }
    format!("{recovery_line}{tcl}")
}

/// A state change the UI asks the kernel to perform.
///
/// Every variant carries enough state to build its own inverse, which is what
/// makes undo and redo mechanical instead of per-command special cases.
#[derive(Debug, Clone, PartialEq)]
pub enum UndoableCommand {
    /// Add a node of `kind` under `id` at canvas coordinates `(x, y)`.
    AddNode {
        /// Identity the new node will use.
        id: NodeId,
        /// Registered cartridge name (e.g. `Blur`).
        kind: String,
        /// Canvas-space X position of the node.
        x: f32,
        /// Canvas-space Y position of the node.
        y: f32,
    },
    /// Remove an existing node.
    ///
    /// The command is a full snapshot so undo can recreate the node, its edited
    /// knobs, and every edge that touched it. The kernel replaces these fields
    /// with the live values before applying, so a stale UI mirror cannot make
    /// the undo lossy.
    RemoveNode {
        /// Node to remove.
        id: NodeId,
        /// Cartridge name, kept so undo can recreate the node.
        kind: String,
        /// Canvas-space X position, kept so undo restores the layout.
        x: f32,
        /// Canvas-space Y position, kept so undo restores the layout.
        y: f32,
        /// Bypass state, kept so undo restores a disabled node disabled.
        disabled: bool,
        /// Full knob table captured at removal time.
        ///
        /// Boxed so the command enum (and every message on the bus) stays
        /// small; the knob table is the only large payload here.
        knobs: Box<KnobTable>,
        /// Every incoming and outgoing edge captured at removal time.
        edges: Vec<EdgeSnapshot>,
        /// Per-knob expression source text captured at removal time.
        expressions: BTreeMap<String, String>,
        /// Linked clone source captured at removal time.
        clone_source: Option<NodeId>,
        /// Original Group source, when captured from the graph.
        group_source: Option<GroupSource>,
    },
    /// Recreate a removed node exactly (the inverse of [`Self::RemoveNode`]).
    RestoreNode {
        /// Node identity to recreate.
        id: NodeId,
        /// Cartridge name.
        kind: String,
        /// Canvas-space X position.
        x: f32,
        /// Canvas-space Y position.
        y: f32,
        /// Bypass state to restore.
        disabled: bool,
        /// Knob values to restore verbatim (boxed for the same reason).
        knobs: Box<KnobTable>,
        /// Edges to reconnect (best effort, since peers may restore later).
        edges: Vec<EdgeSnapshot>,
        /// Per-knob expression source text to restore.
        expressions: BTreeMap<String, String>,
        /// Linked clone source to restore.
        clone_source: Option<NodeId>,
        /// Original Group source, when captured from the graph.
        group_source: Option<GroupSource>,
    },
    /// Connect an upstream output to a downstream input.
    ConnectEdge {
        /// Upstream node.
        from_node: NodeId,
        /// Upstream output port.
        from_port: PortId,
        /// Downstream node.
        to_node: NodeId,
        /// Downstream input port.
        to_port: PortId,
    },
    /// Remove an existing connection.
    DisconnectEdge {
        /// Upstream node.
        from_node: NodeId,
        /// Upstream output port.
        from_port: PortId,
        /// Downstream node.
        to_node: NodeId,
        /// Downstream input port.
        to_port: PortId,
    },
    /// Set a knob, remembering the previous value for undo.
    SetKnob {
        /// Owning node.
        node: NodeId,
        /// Knob name.
        knob: String,
        /// New value.
        value: KnobValue,
        /// Value before this command.
        previous: KnobValue,
    },
    /// Set (or clear) one knob's animation curves.
    ///
    /// An empty `curves` vector removes the knob's animation entirely. Each
    /// channel is one [`AnimationCurve`]; Float/Int knobs use channel 0 and
    /// Color knobs use up to four.
    SetKnobCurve {
        /// Owning node.
        node: NodeId,
        /// Knob name.
        name: String,
        /// New curves, or empty to clear the animation.
        curves: Vec<AnimationCurve>,
        /// Curves before this command, for exact undo.
        previous: Vec<AnimationCurve>,
    },
    /// Set (or clear) one knob's live expression source text.
    SetKnobExpression {
        /// Owning node.
        node: NodeId,
        /// Knob name.
        knob: String,
        /// New expression text, or `None` to clear the expression.
        expression: Option<String>,
        /// Expression before this command, for exact undo.
        previous: Option<String>,
    },
    /// Link a node to a clone source (or clear the link).
    SetCloneSource {
        /// Node whose clone link changes.
        node: NodeId,
        /// New source node, or `None` to unlink.
        source: Option<NodeId>,
        /// Source before this command, for exact undo.
        previous: Option<NodeId>,
    },
    /// Preserve a Group's inner script and declared input arity as one edit.
    SetGroupMetadata {
        id: NodeId,
        raw_group_body: Option<String>,
        group_input_count: usize,
    },
    /// Applied Group metadata with the previous state recorded for undo.
    #[doc(hidden)]
    GroupMetadataChanged {
        id: NodeId,
        current: GroupMetadata,
        previous: GroupMetadata,
    },
    /// Move a node from one canvas position to another.
    MoveNode {
        /// Node being moved.
        id: NodeId,
        /// Canvas-space X before the move.
        from_x: f32,
        /// Canvas-space Y before the move.
        from_y: f32,
        /// Canvas-space X after the move.
        to_x: f32,
        /// Canvas-space Y after the move.
        to_y: f32,
    },
    /// Bypass (`disabled: true`) or re-enable a node.
    ///
    /// A bypassed node never runs its cartridge: the DAG hands its `B` input
    /// straight through. `inverse()` flips the flag back.
    SetDisabled {
        /// Node whose bypass state changes.
        node: NodeId,
        /// New bypass state.
        disabled: bool,
    },
    /// A batch of commands applied atomically as one undo step.
    ///
    /// All sub-commands succeed together or none do. Inverse applies each
    /// sub-command's inverse in reverse order.
    Batch(Vec<UndoableCommand>),
}

impl UndoableCommand {
    /// Whether this command only changes canvas positions, not pixels.
    pub fn is_layout_only(&self) -> bool {
        match self {
            Self::MoveNode { .. } => true,
            Self::Batch(commands) => {
                !commands.is_empty() && commands.iter().all(Self::is_layout_only)
            }
            _ => false,
        }
    }

    fn contains_curve_edit(&self) -> bool {
        match self {
            Self::SetKnobCurve { .. } => true,
            Self::Batch(commands) => commands.iter().any(Self::contains_curve_edit),
            _ => false,
        }
    }

    /// Builds a [`Batch`] from a vector of commands, collapsing a single
    /// command back to itself and returning `None` for an empty vector.
    pub fn from_vec(cmds: Vec<UndoableCommand>) -> Option<UndoableCommand> {
        match cmds.len() {
            0 => None,
            1 => cmds.into_iter().next(),
            _ => Some(UndoableCommand::Batch(cmds)),
        }
    }

    /// Returns the command that exactly reverses `self`.
    pub fn inverse(&self) -> Self {
        match self {
            Self::AddNode { id, kind, x, y } => Self::RemoveNode {
                id: *id,
                kind: kind.clone(),
                x: *x,
                y: *y,
                // A freshly added node is never bypassed.
                disabled: false,
                // A freshly added node still has its registry defaults and no
                // wires, so that is the exact state undo must restore to.
                knobs: Box::new(
                    find_cartridge(kind)
                        .map(|descriptor| (descriptor.default_knobs)())
                        .unwrap_or_default(),
                ),
                edges: Vec::new(),
                expressions: BTreeMap::new(),
                clone_source: None,
                group_source: None,
            },
            Self::RemoveNode {
                id,
                kind,
                x,
                y,
                disabled,
                knobs,
                edges,
                expressions,
                clone_source,
                group_source,
            } => Self::RestoreNode {
                id: *id,
                kind: kind.clone(),
                x: *x,
                y: *y,
                disabled: *disabled,
                knobs: knobs.clone(),
                edges: edges.clone(),
                expressions: expressions.clone(),
                clone_source: *clone_source,
                group_source: group_source.clone(),
            },
            Self::RestoreNode {
                id,
                kind,
                x,
                y,
                disabled,
                knobs,
                edges,
                expressions,
                clone_source,
                group_source,
            } => Self::RemoveNode {
                id: *id,
                kind: kind.clone(),
                x: *x,
                y: *y,
                disabled: *disabled,
                knobs: knobs.clone(),
                edges: edges.clone(),
                expressions: expressions.clone(),
                clone_source: *clone_source,
                group_source: group_source.clone(),
            },
            // Only the applied command records the prior Group state.
            Self::SetGroupMetadata { .. } => Self::Batch(Vec::new()),
            Self::GroupMetadataChanged {
                id,
                current,
                previous,
            } => Self::GroupMetadataChanged {
                id: *id,
                current: previous.clone(),
                previous: current.clone(),
            },
            Self::ConnectEdge {
                from_node,
                from_port,
                to_node,
                to_port,
            } => Self::DisconnectEdge {
                from_node: *from_node,
                from_port: *from_port,
                to_node: *to_node,
                to_port: *to_port,
            },
            Self::DisconnectEdge {
                from_node,
                from_port,
                to_node,
                to_port,
            } => Self::ConnectEdge {
                from_node: *from_node,
                from_port: *from_port,
                to_node: *to_node,
                to_port: *to_port,
            },
            Self::SetKnob {
                node,
                knob,
                value,
                previous,
            } => Self::SetKnob {
                node: *node,
                knob: knob.clone(),
                value: previous.clone(),
                previous: value.clone(),
            },
            Self::SetKnobCurve {
                node,
                name,
                curves,
                previous,
            } => Self::SetKnobCurve {
                node: *node,
                name: name.clone(),
                curves: previous.clone(),
                previous: curves.clone(),
            },
            Self::SetKnobExpression {
                node,
                knob,
                expression,
                previous,
            } => Self::SetKnobExpression {
                node: *node,
                knob: knob.clone(),
                expression: previous.clone(),
                previous: expression.clone(),
            },
            Self::SetCloneSource {
                node,
                source,
                previous,
            } => Self::SetCloneSource {
                node: *node,
                source: *previous,
                previous: *source,
            },
            Self::SetDisabled { node, disabled } => Self::SetDisabled {
                node: *node,
                disabled: !disabled,
            },
            Self::MoveNode {
                id,
                from_x,
                from_y,
                to_x,
                to_y,
            } => Self::MoveNode {
                id: *id,
                from_x: *to_x,
                from_y: *to_y,
                to_x: *from_x,
                to_y: *from_y,
            },
            Self::Batch(cmds) => {
                let inverses: Vec<UndoableCommand> =
                    cmds.iter().rev().map(|cmd| cmd.inverse()).collect();
                Self::Batch(inverses)
            }
        }
    }
}

/// Injected by `tanova-app` so the kernel can purge an external cache
/// (e.g. `DiskCache` in `tanova-io`) without `tanova-kernel` knowing about
/// `tanova-io`. The closure is `Arc<dyn Fn() + Send + Sync>` so it can be
/// called from the kernel thread.
#[derive(Clone)]
pub struct ExternalCachePurger(pub std::sync::Arc<dyn Fn() + Send + Sync>);

/// Work sent from the UI thread to the kernel thread.
#[derive(Debug)]
pub enum KernelMessage {
    /// Apply a reversible command.
    Execute(UndoableCommand),
    /// Update a live curve without recording undo or changing the saved state.
    PreviewKnobCurve {
        node: NodeId,
        name: String,
        curves: Vec<AnimationCurve>,
    },
    /// Update a live knob value without recording undo or changing the saved
    /// state.
    PreviewKnob {
        node: NodeId,
        knob: String,
        value: KnobValue,
    },
    /// Undo the most recent command.
    Undo,
    /// Redo the most recently undone command.
    Redo,
    /// Invalidate in-flight renders.
    BumpEpoch,
    /// Replace the base render context (render state, GPU engine, ...).
    SetBaseContext(EvalContext),
    /// Update persistent Root metadata without replacing the live context.
    SetProjectSettings {
        settings: Option<ProjectSettings>,
        mark_dirty: bool,
    },
    /// The optional comparison target, independent of the primary Viewer route.
    SetWipeNode(Option<NodeId>),
    SetSecondaryViewerNode(Option<NodeId>),
    SetSecondaryViewerRoi(Option<ViewportRoi>),
    SetSecondaryViewerProxy(f32),
    /// Changes the project directory used to resolve relative media paths.
    SetProjectDir(Option<PathBuf>),
    SetViewportRoi(Option<ViewportRoi>),
    /// Choose which node the viewer displays; `None` clears the viewer.
    SetViewerNode(Option<NodeId>),
    /// Atomically route a Nuke-style physical `Viewer` node at `target_node`.
    ///
    /// The kernel reuses (or creates) a `Viewer` cartridge, replaces the input
    /// on `PortId(0)`, binds the viewer, bumps the epoch, and renders - all in
    /// one message so immediate-mode UI cannot race itself.
    RouteNukeViewer {
        /// Node the physical Viewer should look through.
        target_node: NodeId,
        /// Canvas position used when a Viewer node has to be created.
        fallback_pos: (f32, f32),
    },
    /// Evaluate the active viewer target even if nothing else changed.
    RequestRender,
    /// A background worker produced new data; re-render without a graph edit.
    TriggerRender,
    /// Re-evaluate one media node and its downstream consumers.
    ReloadNode {
        /// Node whose external data was invalidated.
        node: NodeId,
    },
    /// Change the frame time used by time-dependent cartridges.
    SetTime(f64),
    /// Reset the dirty flag and clear the undo/redo stacks.
    MarkClean,
    /// Start a fresh empty script.
    NewScript,
    /// Replace the worker's entire DAG and viewer binding.
    ReplaceDag {
        dag: Box<Dag>,
        viewer_target: Option<NodeId>,
    },
    /// Persist the current DAG to a `.nk` file.
    SaveScript {
        path: std::path::PathBuf,
    },
    /// Write a crash-recovery snapshot atomically.
    ///
    /// Never touches the undo stack, the dirty flag, or the viewer: an
    /// auto-save is a background safety net, not a user save. When
    /// `source_path` is set it is recorded as `# tanova_recovery_source` so a
    /// restored session re-binds to the real project, not the snapshot.
    WriteAutoSave {
        /// Snapshot destination (typically `<recovery>/autosave.tnv`).
        path: std::path::PathBuf,
        /// Original project path, when the project has been saved before.
        source_path: Option<std::path::PathBuf>,
        generation: u64,
    },
    /// Render a `Write` node's frame sequence to disk via the registered
    /// `FrameExporter`. Does not mark the project dirty.
    ExecuteWriteNode {
        node: NodeId,
    },
    /// Start an interruptible sequence with explicit options.
    StartWriteRender {
        node: NodeId,
        first: i64,
        last: i64,
        step: i64,
        proxy_scale: f32,
        skip_existing: bool,
    },
    /// Cancel the currently active Write render.
    CancelWriteRender,
    /// Start a background tracking job on a `Tracker` node.
    StartTrack {
        node: NodeId,
        direction: TrackDirection,
        start_frame: i64,
        end_frame: i64,
        proxy_scale: f32,
    },
    /// Cancel the currently active tracking job.
    CancelTrack,
    /// Ask the kernel thread to exit.
    Shutdown,
    /// Purge the DAG cache and any injected external cache (e.g. disk cache),
    /// then report memory stats. Does not touch the viewer frame or dirty flag.
    PurgeCache,
    /// Change the viewer proxy scale (`1.0` = 1:1, `0.5` = 1:2, `0.25` = 1:4).
    /// Coalesced with consecutive `SetProxyScale` messages like `SetTime`.
    SetProxyScale(f32),
}

/// Notifications sent from the kernel thread back to the UI.
#[derive(Debug, Clone)]
pub enum KernelEvent {
    /// Confirms an autosave disk write, independently of project save state.
    AutoSaveFinished {
        path: PathBuf,
        generation: u64,
        ok: bool,
        error: Option<String>,
    },

    PlaybackCacheUpdated(Vec<i64>),
    /// A command was applied and recorded in the undo stack.
    Applied(UndoableCommand),
    /// A command was undone (the inverse is now in effect).
    Undone(UndoableCommand),
    /// A previously undone command was re-applied.
    Redone(UndoableCommand),
    /// A command was rejected and the graph is unchanged.
    CommandFailed {
        /// Command that could not be applied.
        command: UndoableCommand,
        /// Why it failed.
        message: String,
    },
    /// The render epoch advanced to the given value.
    EpochChanged(u64),
    /// The kernel's viewer target changed (including `None` when it was
    /// cleared because the node was deleted or routed elsewhere).
    ViewerChanged(Option<NodeId>),
    WipeFrameReady {
        node: Option<NodeId>,
        epoch: u64,
        proxy_scale: f32,
        packet: Arc<Packet>,
    },
    /// A cartridge panicked; the kernel survived.
    NodeCrashed {
        /// Node that failed.
        node: NodeId,
        /// Captured panic message.
        message: String,
    },
    /// The dirty-state flag flipped; `is_dirty` reflects `UndoStack::is_dirty()`.
    DirtyStateChanged {
        is_dirty: bool,
    },
    /// A script was saved successfully to `path`.
    ScriptSaved {
        path: std::path::PathBuf,
    },
    /// A successful Save As changed these live media path knobs.
    MediaPathsRebased(Vec<(NodeId, String)>),
    /// A script save or load failed.
    ScriptError {
        message: String,
    },
    /// An export has been accepted.
    WriteStarted {
        node: NodeId,
        total_frames: usize,
        first: i64,
        last: i64,
        step: i64,
    },
    /// A frame was written or resumed from a file with an EXR header.
    WriteProgress {
        node: NodeId,
        frame: i64,
        completed_frames: usize,
        total_frames: usize,
        skipped: bool,
        path: PathBuf,
        frame_ms: f64,
    },
    /// An export was interrupted.
    WriteCancelled {
        node: NodeId,
        frames_written: usize,
        frames_skipped: usize,
        last_path: Option<PathBuf>,
    },
    /// Evaluation or encoding failed for a frame.
    WriteFailed {
        node: NodeId,
        frame: i64,
        frames_written: usize,
        frames_skipped: usize,
        message: String,
    },
    /// A `Write` node rendered one frame to disk.
    WriteFrameRendered {
        /// Node being written.
        node: NodeId,
        /// Frame that was written.
        frame: i32,
        /// First frame of the sequence.
        first: i32,
        /// Last frame of the sequence.
        last: i32,
        /// Path the frame was written to.
        path: std::path::PathBuf,
    },
    /// A `Write` node sequence render completed.
    WriteCompleted {
        /// Node that was written.
        node: NodeId,
        /// Number of frames successfully written.
        frames_written: usize,
        /// Path of the last written frame, if any.
        last_path: Option<std::path::PathBuf>,
    },
    /// A tracking job was accepted.
    TrackStarted {
        /// Tracker node being tracked.
        node: NodeId,
        /// Direction and step shape.
        direction: TrackDirection,
        /// Total number of frames that will be tracked.
        total_frames: usize,
        /// First frame argument.
        start_frame: i64,
        /// Last frame argument.
        end_frame: i64,
    },
    /// A single track produced a match for a frame.
    TrackProgress {
        /// Tracker node being tracked.
        node: NodeId,
        /// Frame that was matched.
        frame: i64,
        /// One-based track index.
        track: usize,
        /// Completed frame count so far.
        completed_frames: usize,
        /// Total frame count for the job.
        total_frames: usize,
        /// Matched patch center in logical pixels.
        position: [f32; 2],
        /// Match confidence.
        confidence: f32,
        /// True when the match is flat, ambiguous, or low confidence.
        low_confidence: bool,
    },
    /// A tracking job finished and committed its keyframes.
    TrackCompleted {
        /// Tracker node that was tracked.
        node: NodeId,
        /// Number of frames tracked.
        frames_tracked: usize,
    },
    /// A tracking job was cancelled (committing any tracked prefix).
    TrackCancelled {
        /// Tracker node that was tracked.
        node: NodeId,
        /// Number of frames tracked before cancellation.
        frames_tracked: usize,
    },
    /// A tracking job failed and committed nothing.
    TrackFailed {
        /// Tracker node that failed.
        node: NodeId,
        /// Frame that failed.
        frame: i64,
        /// Number of frames tracked before the failure.
        frames_tracked: usize,
        /// Human-readable failure message.
        message: String,
    },
    /// Memory usage reported after renders, NewScript, ReplaceDag,
    /// ExecuteWriteNode, and PurgeCache so the UI meter stays accurate.
    MemoryStats {
        /// Bytes currently reserved by live `MemoryPermit`s.
        allocated_bytes: usize,
        /// The governor's configured cap.
        max_bytes: usize,
    },
    /// Per-node evaluation timing samples from the last completed frame.
    PerfSnapshot(Vec<NodePerfSample>),
    NodeErrors(Vec<NodeErrorInfo>),
}

// Packets contain type-erased data. Wipe events compare packet identity.
impl PartialEq for KernelEvent {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::PlaybackCacheUpdated(a), Self::PlaybackCacheUpdated(b)) => a == b,
            (Self::Applied(a), Self::Applied(b)) => a == b,
            (Self::Undone(a), Self::Undone(b)) => a == b,
            (Self::Redone(a), Self::Redone(b)) => a == b,
            (
                Self::CommandFailed { command, message },
                Self::CommandFailed {
                    command: other_command,
                    message: other_message,
                },
            ) => command == other_command && message == other_message,
            (Self::EpochChanged(a), Self::EpochChanged(b)) => a == b,
            (Self::ViewerChanged(a), Self::ViewerChanged(b)) => a == b,
            (
                Self::WipeFrameReady {
                    node,
                    epoch,
                    proxy_scale,
                    packet,
                },
                Self::WipeFrameReady {
                    node: other_node,
                    epoch: other_epoch,
                    proxy_scale: other_proxy_scale,
                    packet: other_packet,
                },
            ) => {
                node == other_node
                    && epoch == other_epoch
                    && proxy_scale == other_proxy_scale
                    && Arc::ptr_eq(packet, other_packet)
            }
            (
                Self::NodeCrashed { node, message },
                Self::NodeCrashed {
                    node: other_node,
                    message: other_message,
                },
            ) => node == other_node && message == other_message,
            (
                Self::DirtyStateChanged { is_dirty },
                Self::DirtyStateChanged {
                    is_dirty: other_is_dirty,
                },
            ) => is_dirty == other_is_dirty,
            (Self::ScriptSaved { path }, Self::ScriptSaved { path: other_path }) => {
                path == other_path
            }
            (Self::MediaPathsRebased(a), Self::MediaPathsRebased(b)) => a == b,
            (
                Self::ScriptError { message },
                Self::ScriptError {
                    message: other_message,
                },
            ) => message == other_message,
            (
                Self::WriteStarted {
                    node,
                    total_frames,
                    first,
                    last,
                    step,
                },
                Self::WriteStarted {
                    node: other_node,
                    total_frames: other_total_frames,
                    first: other_first,
                    last: other_last,
                    step: other_step,
                },
            ) => {
                node == other_node
                    && total_frames == other_total_frames
                    && first == other_first
                    && last == other_last
                    && step == other_step
            }
            (
                Self::WriteProgress {
                    node,
                    frame,
                    completed_frames,
                    total_frames,
                    skipped,
                    path,
                    frame_ms,
                },
                Self::WriteProgress {
                    node: other_node,
                    frame: other_frame,
                    completed_frames: other_completed_frames,
                    total_frames: other_total_frames,
                    skipped: other_skipped,
                    path: other_path,
                    frame_ms: other_frame_ms,
                },
            ) => {
                node == other_node
                    && frame == other_frame
                    && completed_frames == other_completed_frames
                    && total_frames == other_total_frames
                    && skipped == other_skipped
                    && path == other_path
                    && frame_ms == other_frame_ms
            }
            (
                Self::WriteCancelled {
                    node,
                    frames_written,
                    frames_skipped,
                    last_path,
                },
                Self::WriteCancelled {
                    node: other_node,
                    frames_written: other_frames_written,
                    frames_skipped: other_frames_skipped,
                    last_path: other_last_path,
                },
            ) => {
                node == other_node
                    && frames_written == other_frames_written
                    && frames_skipped == other_frames_skipped
                    && last_path == other_last_path
            }
            (
                Self::WriteFailed {
                    node,
                    frame,
                    frames_written,
                    frames_skipped,
                    message,
                },
                Self::WriteFailed {
                    node: other_node,
                    frame: other_frame,
                    frames_written: other_frames_written,
                    frames_skipped: other_frames_skipped,
                    message: other_message,
                },
            ) => {
                node == other_node
                    && frame == other_frame
                    && frames_written == other_frames_written
                    && frames_skipped == other_frames_skipped
                    && message == other_message
            }
            (
                Self::WriteFrameRendered {
                    node,
                    frame,
                    first,
                    last,
                    path,
                },
                Self::WriteFrameRendered {
                    node: other_node,
                    frame: other_frame,
                    first: other_first,
                    last: other_last,
                    path: other_path,
                },
            ) => {
                node == other_node
                    && frame == other_frame
                    && first == other_first
                    && last == other_last
                    && path == other_path
            }
            (
                Self::WriteCompleted {
                    node,
                    frames_written,
                    last_path,
                },
                Self::WriteCompleted {
                    node: other_node,
                    frames_written: other_frames_written,
                    last_path: other_last_path,
                },
            ) => {
                node == other_node
                    && frames_written == other_frames_written
                    && last_path == other_last_path
            }
            (
                Self::TrackStarted {
                    node,
                    direction,
                    total_frames,
                    start_frame,
                    end_frame,
                },
                Self::TrackStarted {
                    node: other_node,
                    direction: other_direction,
                    total_frames: other_total_frames,
                    start_frame: other_start_frame,
                    end_frame: other_end_frame,
                },
            ) => {
                node == other_node
                    && direction == other_direction
                    && total_frames == other_total_frames
                    && start_frame == other_start_frame
                    && end_frame == other_end_frame
            }
            (
                Self::TrackProgress {
                    node,
                    frame,
                    track,
                    completed_frames,
                    total_frames,
                    position,
                    confidence,
                    low_confidence,
                },
                Self::TrackProgress {
                    node: other_node,
                    frame: other_frame,
                    track: other_track,
                    completed_frames: other_completed_frames,
                    total_frames: other_total_frames,
                    position: other_position,
                    confidence: other_confidence,
                    low_confidence: other_low_confidence,
                },
            ) => {
                node == other_node
                    && frame == other_frame
                    && track == other_track
                    && completed_frames == other_completed_frames
                    && total_frames == other_total_frames
                    && position == other_position
                    && confidence == other_confidence
                    && low_confidence == other_low_confidence
            }
            (
                Self::TrackCompleted {
                    node,
                    frames_tracked,
                },
                Self::TrackCompleted {
                    node: other_node,
                    frames_tracked: other_frames_tracked,
                },
            ) => node == other_node && frames_tracked == other_frames_tracked,
            (
                Self::TrackCancelled {
                    node,
                    frames_tracked,
                },
                Self::TrackCancelled {
                    node: other_node,
                    frames_tracked: other_frames_tracked,
                },
            ) => node == other_node && frames_tracked == other_frames_tracked,
            (
                Self::TrackFailed {
                    node,
                    frame,
                    frames_tracked,
                    message,
                },
                Self::TrackFailed {
                    node: other_node,
                    frame: other_frame,
                    frames_tracked: other_frames_tracked,
                    message: other_message,
                },
            ) => {
                node == other_node
                    && frame == other_frame
                    && frames_tracked == other_frames_tracked
                    && message == other_message
            }
            (
                Self::MemoryStats {
                    allocated_bytes,
                    max_bytes,
                },
                Self::MemoryStats {
                    allocated_bytes: other_allocated_bytes,
                    max_bytes: other_max_bytes,
                },
            ) => allocated_bytes == other_allocated_bytes && max_bytes == other_max_bytes,
            (Self::PerfSnapshot(a), Self::PerfSnapshot(b)) => a == b,
            (Self::NodeErrors(a), Self::NodeErrors(b)) => a == b,
            _ => false,
        }
    }
}

/// One per-node evaluation timing sample from a single `evaluate_pull`
/// traversal. `from_cache` is `true` when the node was served from the
/// DAG cache (no cartridge ran).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NodePerfSample {
    /// The node that was evaluated (or served from cache).
    pub node: NodeId,
    /// Evaluation time in microseconds (floored at 1).
    pub eval_us: u64,
    /// `true` when the result came from the DAG cache.
    pub from_cache: bool,
}

/// Exact failure report for one node during a viewer render pass.
///
/// `node` is the failing origin - never a downstream consumer - so the UI can
/// paint `"ERR"`/`"CRASH"` on the right card.
#[derive(Debug, Clone, PartialEq)]
pub struct NodeErrorInfo {
    /// The failing node.
    pub node: NodeId,
    /// Human-readable error message.
    pub message: String,
    /// `true` when the node panicked (airbag caught) rather than returning a
    /// plain `NodeError`.
    pub crashed: bool,
}

/// Metadata for a rendered frame delivered off-screen to the UI.
///
/// The packet carries the cartridge output (for the current renderer, a
/// `Raster2D` behind an `Arc`); the kernel itself stays blind to its type.
///
/// A **cleared** notification is one whose packet is empty. The kernel sends
/// one whenever the viewer has nothing displayable (no target, dead target,
/// evaluation error, or a chain that produced no payload), so the UI never
/// keeps showing pixels that the graph no longer backs.
#[derive(Debug, Clone)]
pub struct FrameNotification {
    /// Node the viewer asked to render, or `None` when there is no target.
    pub node: Option<NodeId>,
    /// Render epoch that produced the frame.
    pub epoch: u64,
    /// Proxy scale the kernel rendered the pixels at (`1.0` = full resolution).
    pub proxy_scale: f32,
    /// The evaluated packet, ready for the UI to inspect.
    pub packet: Arc<Packet>,
    /// Viewport ROI used to render the packet, or `None` for a full frame.
    pub viewport_roi: Option<ViewportRoi>,
    /// Authoritative graph revision the kernel stamped on this frame.
    ///
    /// The UI uses this instead of its own optimistic counter so retained
    /// exterior pixels from a previous graph revision are never mistaken for
    /// current pixels.
    pub graph_revision: u64,
}

impl FrameNotification {
    /// Builds a notification carrying a real payload.
    pub fn frame(node: NodeId, epoch: u64, packet: Arc<Packet>) -> Self {
        Self {
            node: Some(node),
            epoch,
            proxy_scale: 1.0,
            packet,
            viewport_roi: None,
            graph_revision: 0,
        }
    }

    /// Builds a notification that tells the UI to clear the viewer.
    pub fn cleared(node: Option<NodeId>, epoch: u64) -> Self {
        Self {
            node,
            epoch,
            proxy_scale: 1.0,
            packet: Arc::new(Packet::new()),
            viewport_roi: None,
            graph_revision: 0,
        }
    }

    /// Records the viewport ROI the rendered pixels are authoritative for.
    pub fn with_viewport_roi(mut self, viewport_roi: Option<ViewportRoi>) -> Self {
        self.viewport_roi = viewport_roi;
        self
    }

    /// Records the authoritative graph revision the kernel stamped on this frame.
    pub fn with_graph_revision(mut self, graph_revision: u64) -> Self {
        self.graph_revision = graph_revision;
        self
    }

    /// `true` when this notification carries no displayable payload.
    pub fn is_cleared(&self) -> bool {
        self.packet.is_empty()
    }
}

/// Linear undo/redo history of applied commands.
#[derive(Debug, Default)]
pub struct UndoStack {
    undo: Vec<(u64, UndoableCommand)>,
    redo: Vec<(u64, UndoableCommand)>,
    /// Strictly monotonic id assigned to every push or coalesced update.
    next_op_id: u64,
    /// Time of the last `push`, used for time-bounded gesture coalesing.
    last_push_time: Option<std::time::Instant>,
    /// High-water op_id at the last save; `is_dirty` compares against this.
    saved_op_id: u64,
    project_settings_dirty: bool,
}

/// Maximum time between pushes for gestures to be coalesced.
const COALESCE_WINDOW_MS: u64 = 400;

/// Tolerance under which two `MoveNode` origins count as the same drag start.
///
/// The canvas stamps the latched press position onto every frame of one
/// press-to-release drag, so matching origins identify one gesture even when
/// the artist pauses for longer than [`COALESCE_WINDOW_MS`].
const SAME_ORIGIN_EPSILON: f32 = 1e-4;

/// `true` when both points describe the same drag origin.
fn same_origin(a: (f32, f32), b: (f32, f32)) -> bool {
    (a.0 - b.0).abs() <= SAME_ORIGIN_EPSILON && (a.1 - b.1).abs() <= SAME_ORIGIN_EPSILON
}

/// `true` when two `SetKnob` commands belong to one typing session.
///
/// The properties panel latches the value the artist saw before typing and
/// reports it as `previous` on every keystroke of that session. Identical,
/// non-identity origins therefore identify one edit even when a pause between
/// keystrokes outlives [`COALESCE_WINDOW_MS`].
fn same_knob_session(
    last_value: &KnobValue,
    last_previous: &KnobValue,
    previous: &KnobValue,
) -> bool {
    last_previous == previous && last_previous != last_value
}

/// `true` when consecutive `SetKnob`s on one `(node, knob)` may merge.
///
/// A push inside [`COALESCE_WINDOW_MS`] always merges; a later one only when it
/// continues the same typing session.
fn knobs_share_session(
    last_value: &KnobValue,
    last_previous: &KnobValue,
    previous: &KnobValue,
    within_window: bool,
) -> bool {
    within_window || same_knob_session(last_value, last_previous, previous)
}

/// `true` when two `Batch`es move the same node sequence from the same origins.
///
/// `within_window` keeps the historical "same ids are enough" behaviour for
/// quick successive pushes; a stale gesture must also share origins.
fn batches_share_gesture(
    last: &[UndoableCommand],
    incoming: &[UndoableCommand],
    within_window: bool,
) -> bool {
    if last.is_empty() || last.len() != incoming.len() {
        return false;
    }
    last.iter().zip(incoming.iter()).all(|(a, b)| {
        matches!(
            (a, b),
            (
                UndoableCommand::MoveNode {
                    id: id_a,
                    from_x: from_x_a,
                    from_y: from_y_a,
                    ..
                },
                UndoableCommand::MoveNode {
                    id: id_b,
                    from_x: from_x_b,
                    from_y: from_y_b,
                    ..
                },
            ) if id_a == id_b
                && (within_window || same_origin((*from_x_a, *from_y_a), (*from_x_b, *from_y_b)))
        )
    })
}

/// `true` when two batches describe the same knob-edit session.
///
/// Every pair must be a `SetKnob` on the same `(node, knob)` or a
/// `SetKnobCurve` on the same `(node, name)`, and at least one pair must
/// actually match. This is the shape the properties panel emits when it
/// auto-keys an already-animated knob.
fn batches_share_knob_session(last: &[UndoableCommand], incoming: &[UndoableCommand]) -> bool {
    if last.is_empty() || last.len() != incoming.len() {
        return false;
    }
    // Completed Curve Editor / Dope Sheet gestures commit `Batch([SetKnobCurve])`
    // without a `SetKnob` specifically to establish an isolated undo boundary.
    // Only coalesce continuous Properties auto-key sessions that carry a `SetKnob`.
    if !last
        .iter()
        .any(|cmd| matches!(cmd, UndoableCommand::SetKnob { .. }))
    {
        return false;
    }
    let mut matched = false;
    for (a, b) in last.iter().zip(incoming.iter()) {
        let same = match (a, b) {
            (
                UndoableCommand::SetKnob {
                    node: node_a,
                    knob: knob_a,
                    ..
                },
                UndoableCommand::SetKnob {
                    node: node_b,
                    knob: knob_b,
                    ..
                },
            ) => node_a == node_b && knob_a == knob_b,
            (
                UndoableCommand::SetKnobCurve {
                    node: node_a,
                    name: name_a,
                    ..
                },
                UndoableCommand::SetKnobCurve {
                    node: node_b,
                    name: name_b,
                    ..
                },
            ) => node_a == node_b && name_a == name_b,
            (
                UndoableCommand::SetKnobExpression {
                    node: node_a,
                    knob: knob_a,
                    ..
                },
                UndoableCommand::SetKnobExpression {
                    node: node_b,
                    knob: knob_b,
                    ..
                },
            ) => node_a == node_b && knob_a == knob_b,
            _ => false,
        };
        if !same {
            return false;
        }
        matched = true;
    }
    matched
}

impl UndoStack {
    /// Creates an empty history.
    pub fn new() -> Self {
        Self {
            undo: Vec::new(),
            redo: Vec::new(),
            next_op_id: 1,
            last_push_time: None,
            saved_op_id: 0,
            project_settings_dirty: false,
        }
    }

    /// Breaks the coalescing window so the next push starts a new gesture.
    /// Useful as a test helper or when a deliberate user action (e.g. mouse
    /// release) ends a drag.
    pub fn break_coalescing(&mut self) {
        self.last_push_time = None;
    }

    /// Returns the top undo entry's `op_id`, or `0` when the undo stack is
    /// empty.
    pub fn current_op_id(&self) -> u64 {
        self.undo.last().map(|(op_id, _)| *op_id).unwrap_or(0)
    }

    /// Marks the current state as saved, clearing the dirty flag.
    pub fn mark_saved(&mut self) {
        self.saved_op_id = self.current_op_id();
        self.project_settings_dirty = false;
    }

    /// Clears undo and redo, resets the coalescing timer, and marks the stack
    /// as clean at the current op id.
    pub fn clear_and_mark_clean(&mut self) {
        self.undo.clear();
        self.redo.clear();
        self.last_push_time = None;
        self.mark_saved();
    }

    /// Returns `true` when the graph has unsaved changes since the last save.
    pub fn is_dirty(&self) -> bool {
        self.project_settings_dirty || self.current_op_id() != self.saved_op_id
    }

    /// Records a newly applied command and drops any redo branch.
    ///
    /// Coalescing happens when the redo stack is empty and either:
    /// - the new command continues the same drag gesture (same `MoveNode`
    ///   origin), no matter how long the artist paused mid-drag, or
    /// - it arrives within [`COALESCE_WINDOW_MS`] of the previous push.
    ///
    /// Consecutive `SetKnob` on the same `(node, knob)`, consecutive `MoveNode`
    /// on the same `id`, and consecutive `Batch` moves for the same node
    /// sequence are the only coalescable shapes.
    pub fn push(&mut self, command: UndoableCommand) {
        let now = std::time::Instant::now();
        let redo_empty = self.redo.is_empty();
        let within_window = redo_empty
            && self
                .last_push_time
                .is_some_and(|t| now.duration_since(t).as_millis() <= COALESCE_WINDOW_MS as u128);

        self.redo.clear();
        self.last_push_time = Some(now);

        if redo_empty && self.try_coalesce(&command, within_window).is_some() {
            return;
        }

        let op_id = self.next_op_id;
        self.next_op_id = self.next_op_id.saturating_add(1);
        self.undo.push((op_id, command));
    }

    /// Attempts to coalesce `command` with the top of the undo stack.
    ///
    /// `within_window` is `true` when the previous push happened recently. A
    /// matching drag origin or knob typing session coalesces even when it is
    /// `false`.
    ///
    /// Returns `Some(())` when coalescing happened (the stack was modified in
    /// place), `None` otherwise.
    fn try_coalesce(&mut self, command: &UndoableCommand, within_window: bool) -> Option<()> {
        let last = self.undo.last_mut()?;

        match (&mut last.1, command) {
            // Coalesce consecutive SetKnob on the same (node, knob).
            (
                UndoableCommand::SetKnob {
                    node: last_node,
                    knob: last_knob,
                    value: last_value,
                    previous: last_previous,
                    ..
                },
                UndoableCommand::SetKnob {
                    node,
                    knob,
                    value,
                    previous,
                    ..
                },
            ) if *last_node == *node
                && *last_knob == *knob
                && knob != "name"
                && knobs_share_session(last_value, last_previous, previous, within_window) =>
            {
                *last_value = value.clone();
                // Keep the earliest `previous` for correct undo semantics.
                // A coalesced update still advances the monotonic op id.
                last.0 = self.next_op_id;
                self.next_op_id = self.next_op_id.saturating_add(1);
                Some(())
            }
            // Coalesce consecutive SetKnobCurve on the same (node, name).
            (
                UndoableCommand::SetKnobCurve {
                    node: last_node,
                    name: last_name,
                    curves: last_curves,
                    ..
                },
                UndoableCommand::SetKnobCurve {
                    node, name, curves, ..
                },
            ) if *last_node == *node && *last_name == *name && within_window => {
                *last_curves = curves.clone();
                // Keep the earliest `previous` for correct undo semantics.
                last.0 = self.next_op_id;
                self.next_op_id = self.next_op_id.saturating_add(1);
                Some(())
            }
            // Coalesce consecutive SetKnobExpression on the same (node, knob).
            (
                UndoableCommand::SetKnobExpression {
                    node: last_node,
                    knob: last_knob,
                    expression: last_expression,
                    ..
                },
                UndoableCommand::SetKnobExpression {
                    node,
                    knob,
                    expression,
                    ..
                },
            ) if *last_node == *node && *last_knob == *knob && within_window => {
                *last_expression = expression.clone();
                // Keep the earliest `previous` for correct undo semantics.
                last.0 = self.next_op_id;
                self.next_op_id = self.next_op_id.saturating_add(1);
                Some(())
            }
            // Coalesce consecutive MoveNode on the same id and drag origin.
            (
                UndoableCommand::MoveNode {
                    id: last_id,
                    from_x: last_from_x,
                    from_y: last_from_y,
                    to_x: last_to_x,
                    to_y: last_to_y,
                    ..
                },
                UndoableCommand::MoveNode {
                    id,
                    from_x,
                    from_y,
                    to_x,
                    to_y,
                    ..
                },
            ) if *last_id == *id
                && (within_window
                    || same_origin((*last_from_x, *last_from_y), (*from_x, *from_y))) =>
            {
                *last_to_x = *to_x;
                *last_to_y = *to_y;
                // Keep the earliest from_x/from_y.
                // A coalesced update still advances the monotonic op id.
                last.0 = self.next_op_id;
                self.next_op_id = self.next_op_id.saturating_add(1);
                Some(())
            }
            // Coalesce consecutive Batch([SetKnob, SetKnobCurve]) edits of the
            // same knob inside the coalescing window.
            (UndoableCommand::Batch(last_cmds), UndoableCommand::Batch(cmds))
                if within_window && batches_share_knob_session(last_cmds, cmds) =>
            {
                for (last_cmd, cmd) in last_cmds.iter_mut().zip(cmds.iter()) {
                    match (last_cmd, cmd) {
                        (
                            UndoableCommand::SetKnob {
                                value: last_value, ..
                            },
                            UndoableCommand::SetKnob { value, .. },
                        ) => *last_value = value.clone(),
                        (
                            UndoableCommand::SetKnobCurve {
                                curves: last_curves,
                                ..
                            },
                            UndoableCommand::SetKnobCurve { curves, .. },
                        ) => *last_curves = curves.clone(),
                        (
                            UndoableCommand::SetKnobExpression {
                                expression: last_expression,
                                ..
                            },
                            UndoableCommand::SetKnobExpression { expression, .. },
                        ) => *last_expression = expression.clone(),
                        _ => {}
                    }
                }
                // Keep the earliest `previous` values for exact undo.
                last.0 = self.next_op_id;
                self.next_op_id = self.next_op_id.saturating_add(1);
                Some(())
            }
            // Coalesce consecutive Batch of MoveNodes for the same node sequence.
            (UndoableCommand::Batch(last_cmds), UndoableCommand::Batch(cmds))
                if batches_share_gesture(last_cmds, cmds, within_window) =>
            {
                for (last_cmd, cmd) in last_cmds.iter_mut().zip(cmds.iter()) {
                    if let (
                        UndoableCommand::MoveNode {
                            to_x: last_to_x,
                            to_y: last_to_y,
                            ..
                        },
                        UndoableCommand::MoveNode { to_x, to_y, .. },
                    ) = (last_cmd, cmd)
                    {
                        *last_to_x = *to_x;
                        *last_to_y = *to_y;
                    }
                }
                // A coalesced update still advances the monotonic op id.
                last.0 = self.next_op_id;
                self.next_op_id = self.next_op_id.saturating_add(1);
                Some(())
            }
            _ => None,
        }
    }

    /// Pops the last applied command, moving it onto the redo stack.
    ///
    /// The caller applies `command.inverse()` to the world.
    pub fn undo(&mut self) -> Option<UndoableCommand> {
        let (op_id, command) = self.undo.pop()?;
        self.redo.push((op_id, command.clone()));
        Some(command)
    }

    /// Pops the last undone command, moving it back onto the undo stack.
    ///
    /// The caller re-applies the returned command to the world.
    pub fn redo(&mut self) -> Option<UndoableCommand> {
        let (op_id, command) = self.redo.pop()?;
        self.undo.push((op_id, command.clone()));
        Some(command)
    }

    /// Returns `true` if there is something to undo.
    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    /// Returns `true` if there is something to redo.
    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }
}

#[derive(Clone, Default)]
struct WriteCancellation {
    flag: Arc<AtomicBool>,
    signal_lock: Arc<Mutex<()>>,
}

impl WriteCancellation {
    fn signal(
        &self,
        epoch: &RenderEpoch,
        messages: &Sender<KernelMessage>,
        message: KernelMessage,
    ) {
        let _guard = self
            .signal_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.flag.store(true, Ordering::SeqCst);
        epoch.bump();
        let _ = messages.send(message);
    }

    fn reset_for_start(&self) {
        // If a signal is already underway, wait until its message is queued.
        // The worker drains that message before ticking the new job.
        let _guard = self
            .signal_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.flag.store(false, Ordering::SeqCst);
    }
}

/// Owner-side handle to a running kernel thread.
///
/// Dropping the handle (or calling [`KernelHandle::shutdown`]) stops the
/// worker.
pub struct KernelHandle {
    messages: Sender<KernelMessage>,
    events: Receiver<KernelEvent>,
    frames: Receiver<FrameNotification>,
    secondary_frames: Receiver<FrameNotification>,
    /// The worker's render epoch, shared so the UI can preempt a stale render.
    epoch: RenderEpoch,
    write_cancel: WriteCancellation,
    track_cancel: WriteCancellation,
    thread: Option<JoinHandle<()>>,
}

impl KernelHandle {
    /// Spawns the `tanova-kernel` worker thread.
    pub fn spawn() -> std::io::Result<Self> {
        Self::spawn_with_governor(MemoryGovernor::new(usize::MAX))
    }

    /// Spawns the worker with a shared memory cap and fresh render epoch.
    pub fn spawn_with_governor(governor: MemoryGovernor) -> std::io::Result<Self> {
        let (message_tx, message_rx) = unbounded();
        let (event_tx, event_rx) = unbounded();
        let (frame_tx, frame_rx) = unbounded();
        let (secondary_tx, secondary_rx) = unbounded();

        let epoch = RenderEpoch::new();

        let worker_epoch = epoch.clone();
        let write_cancel = WriteCancellation::default();
        let worker_cancel = write_cancel.clone();
        let track_cancel = WriteCancellation::default();
        let worker_track_cancel = track_cancel.clone();
        let thread = thread::Builder::new()
            .name("tanova-kernel".into())
            .spawn(move || {
                kernel_loop(
                    message_rx,
                    event_tx,
                    frame_tx,
                    secondary_tx,
                    governor,
                    worker_epoch,
                    &worker_cancel,
                    &worker_track_cancel,
                );
            })?;

        Ok(Self {
            messages: message_tx,
            events: event_rx,
            frames: frame_rx,
            secondary_frames: secondary_rx,
            epoch,
            write_cancel,
            track_cancel,
            thread: Some(thread),
        })
    }

    /// The shared render epoch.
    ///
    /// Bumping it from the UI thread abandons a render the worker already
    /// started for a now-stale state, so the next frame reflects the newest
    /// knob/time value instead of an outdated one.
    pub fn render_epoch(&self) -> &RenderEpoch {
        &self.epoch
    }

    /// Sends a message to the kernel thread.
    #[allow(clippy::result_large_err)]
    pub fn send(&self, message: KernelMessage) -> Result<(), SendError<KernelMessage>> {
        self.messages.send(message)
    }

    /// Clones the message sender so background workers can wake the kernel.
    pub fn sender(&self) -> Sender<KernelMessage> {
        self.messages.clone()
    }

    /// Receives kernel events on the UI thread.
    pub fn events(&self) -> &Receiver<KernelEvent> {
        &self.events
    }

    /// Receives off-screen frame notifications on the UI thread.
    pub fn frames(&self) -> &Receiver<FrameNotification> {
        &self.frames
    }

    /// Receives Viewer 2 frames independently of Viewer 1 and Wipe.
    pub fn secondary_frames(&self) -> &Receiver<FrameNotification> {
        &self.secondary_frames
    }

    /// Requests cancellation of the active Write, including an in-flight DAG pull.
    pub fn cancel_write_render(&self) {
        self.write_cancel.signal(
            &self.epoch,
            &self.messages,
            KernelMessage::CancelWriteRender,
        );
    }

    /// Starts a background tracking job on `node`.
    #[allow(clippy::result_large_err)]
    pub fn start_track(
        &self,
        node: NodeId,
        direction: TrackDirection,
        start_frame: i64,
        end_frame: i64,
        proxy_scale: f32,
    ) -> Result<(), SendError<KernelMessage>> {
        self.track_cancel.reset_for_start();
        self.messages.send(KernelMessage::StartTrack {
            node,
            direction,
            start_frame,
            end_frame,
            proxy_scale,
        })
    }

    /// Requests cancellation of the active tracking job and preempts its pull.
    pub fn cancel_track(&self) {
        self.track_cancel
            .signal(&self.epoch, &self.messages, KernelMessage::CancelTrack);
    }

    /// Asks the worker to stop and waits for it to exit.
    pub fn shutdown(mut self) {
        // Bump the render epoch first so any in-flight preemptible render
        // aborts immediately instead of blocking on `join()`.
        self.write_cancel
            .signal(&self.epoch, &self.messages, KernelMessage::Shutdown);
        self.track_cancel
            .signal(&self.epoch, &self.messages, KernelMessage::Shutdown);
        self.join();
    }

    fn join(&mut self) {
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl Drop for KernelHandle {
    fn drop(&mut self) {
        // Bump the render epoch first so any in-flight preemptible render
        // aborts immediately instead of blocking on `join()`.
        self.write_cancel
            .signal(&self.epoch, &self.messages, KernelMessage::Shutdown);
        self.track_cancel
            .signal(&self.epoch, &self.messages, KernelMessage::Shutdown);
        self.join();
    }
}

/// Collapses a drained batch of messages down to the minimum needed to render.
///
/// Only consecutive mutations of the same target merge: `SetKnob` on the same
/// `(node, knob)`, `MoveNode` of the same node, and `Batch`es moving the same
/// node list. The earliest `from` is preserved and the latest `to` wins, so the
/// undo stack still records exactly one gesture.
///
/// Messages in one drain batch are inherently a tight burst, so the time
/// window is treated as satisfied and only the target has to match.
fn coalesce_batch(batch: Vec<KernelMessage>) -> Vec<KernelMessage> {
    let mut coalesced: Vec<KernelMessage> = Vec::with_capacity(batch.len());
    for message in batch {
        let merged = match (&message, coalesced.last_mut()) {
            (
                KernelMessage::PreviewKnobCurve { node, name, curves },
                Some(KernelMessage::PreviewKnobCurve {
                    node: prior_node,
                    name: prior_name,
                    curves: prior_curves,
                }),
            ) if node == prior_node && name == prior_name => {
                prior_curves.clone_from(curves);
                true
            }
            (
                KernelMessage::PreviewKnob { node, knob, value },
                Some(KernelMessage::PreviewKnob {
                    node: prior_node,
                    knob: prior_knob,
                    value: prior_value,
                }),
            ) if node == prior_node && knob == prior_knob => {
                *prior_value = value.clone();
                true
            }
            // Rapid scrubbing queues many frames while one render is in
            // flight. Only the newest requested frame matters, so collapse
            // consecutive `SetTime`s (non-`SetTime` messages keep their order).
            (KernelMessage::SetTime(frame), Some(KernelMessage::SetTime(last_frame))) => {
                *last_frame = *frame;
                true
            }
            (KernelMessage::SetViewportRoi(roi), Some(KernelMessage::SetViewportRoi(last))) => {
                *last = *roi;
                true
            }
            (
                KernelMessage::SetSecondaryViewerRoi(roi),
                Some(KernelMessage::SetSecondaryViewerRoi(last)),
            ) => {
                *last = *roi;
                true
            }
            // Only the latest proxy scale matters; collapse consecutive
            // `SetProxyScale`s so a burst of proxy toggles evaluates once.
            (
                KernelMessage::SetProxyScale(scale),
                Some(KernelMessage::SetProxyScale(last_scale)),
            ) => {
                *last_scale = *scale;
                true
            }
            (
                KernelMessage::SetSecondaryViewerProxy(scale),
                Some(KernelMessage::SetSecondaryViewerProxy(last_scale)),
            ) => {
                *last_scale = *scale;
                true
            }
            (
                KernelMessage::Execute(UndoableCommand::SetKnob {
                    node,
                    knob,
                    value,
                    previous,
                }),
                Some(KernelMessage::Execute(UndoableCommand::SetKnob {
                    node: last_node,
                    knob: last_knob,
                    value: last_value,
                    previous: last_previous,
                })),
            ) if last_node == node
                && last_knob == knob
                && knob != "name"
                && knobs_share_session(last_value, last_previous, previous, true) =>
            {
                *last_value = value.clone();
                true
            }
            (
                KernelMessage::Execute(UndoableCommand::SetKnobExpression {
                    node,
                    knob,
                    expression,
                    ..
                }),
                Some(KernelMessage::Execute(UndoableCommand::SetKnobExpression {
                    node: last_node,
                    knob: last_knob,
                    expression: last_expression,
                    ..
                })),
            ) if last_node == node && last_knob == knob => {
                *last_expression = expression.clone();
                true
            }
            (
                KernelMessage::Execute(UndoableCommand::MoveNode {
                    id,
                    from_x,
                    from_y,
                    to_x,
                    to_y,
                }),
                Some(KernelMessage::Execute(UndoableCommand::MoveNode {
                    id: last_id,
                    from_x: last_from_x,
                    from_y: last_from_y,
                    to_x: last_to_x,
                    to_y: last_to_y,
                })),
            ) if last_id == id && same_origin((*last_from_x, *last_from_y), (*from_x, *from_y)) => {
                *last_to_x = *to_x;
                *last_to_y = *to_y;
                true
            }
            (
                KernelMessage::Execute(UndoableCommand::Batch(cmds)),
                Some(KernelMessage::Execute(UndoableCommand::Batch(last_cmds))),
            ) if batches_share_knob_session(last_cmds, cmds) => {
                // Auto-key drags emit `Batch([SetKnob, SetKnobCurve])` once per
                // UI frame. Collapse the whole burst the same way plain
                // `SetKnob` drags collapse: keep the earliest `previous` and
                // the newest value/curves.
                for (last_cmd, cmd) in last_cmds.iter_mut().zip(cmds.iter()) {
                    match (last_cmd, cmd) {
                        (
                            UndoableCommand::SetKnob {
                                value: last_value, ..
                            },
                            UndoableCommand::SetKnob { value, .. },
                        ) => *last_value = value.clone(),
                        (
                            UndoableCommand::SetKnobCurve {
                                curves: last_curves,
                                ..
                            },
                            UndoableCommand::SetKnobCurve { curves, .. },
                        ) => *last_curves = curves.clone(),
                        (
                            UndoableCommand::SetKnobExpression {
                                expression: last_expression,
                                ..
                            },
                            UndoableCommand::SetKnobExpression { expression, .. },
                        ) => *last_expression = expression.clone(),
                        _ => {}
                    }
                }
                true
            }
            (
                KernelMessage::Execute(UndoableCommand::Batch(cmds)),
                Some(KernelMessage::Execute(UndoableCommand::Batch(last_cmds))),
            ) if batches_share_gesture(last_cmds, cmds, true) => {
                for (last_cmd, cmd) in last_cmds.iter_mut().zip(cmds.iter()) {
                    if let (
                        UndoableCommand::MoveNode {
                            to_x: last_to_x,
                            to_y: last_to_y,
                            ..
                        },
                        UndoableCommand::MoveNode { to_x, to_y, .. },
                    ) = (last_cmd, cmd)
                    {
                        *last_to_x = *to_x;
                        *last_to_y = *to_y;
                    }
                }
                true
            }
            _ => false,
        };
        if !merged {
            coalesced.push(message);
        }
    }
    coalesced
}

/// Body of the `tanova-kernel` thread.
struct WriteRequest {
    node: NodeId,
    first: i64,
    last: i64,
    step: i64,
    proxy_scale: f32,
    skip_existing: bool,
    legacy: bool,
}

struct ActiveWriteJob {
    request: WriteRequest,
    knobs: KnobTable,
    exporter: ContextFrameExporter,
    resolver: Option<ContextFramePathResolver>,
    context: EvalContext,
    total_frames: usize,
    next_frame: i64,
    frames_written: usize,
    frames_skipped: usize,
    last_path: Option<PathBuf>,
}

enum WriteOutcome {
    Completed,
    Cancelled,
    Failed(String),
}

/// Standalone kernels have no EXR crate. Check the signature, version and
/// attribute framing before trusting a file as a resume candidate.
fn probe_exr_header(path: &Path) -> std::io::Result<bool> {
    let file = std::fs::File::open(path)?;
    let len = file.metadata()?.len();
    if len < 32 {
        return Ok(false);
    }
    let mut reader = std::io::BufReader::new(file);
    let mut prefix = [0; 8];
    reader.read_exact(&mut prefix)?;
    if prefix[..4] != [0x76, 0x2f, 0x31, 0x01] || !matches!(prefix[4], 1 | 2) {
        return Ok(false);
    }
    let mut text = Vec::new();
    let mut has_attributes = false;
    loop {
        text.clear();
        (&mut reader).take(256).read_until(0, &mut text)?;
        match text.as_slice() {
            [0] => return Ok(has_attributes && len.saturating_sub(reader.stream_position()?) >= 16),
            [_, .., 0] => {}
            _ => return Ok(false),
        }
        text.clear();
        (&mut reader).take(256).read_until(0, &mut text)?;
        if text.len() < 2 || text.last() != Some(&0) {
            return Ok(false);
        }
        let mut size = [0; 4];
        reader.read_exact(&mut size)?;
        let end = reader
            .stream_position()?
            .saturating_add(u64::from(u32::from_le_bytes(size)));
        if end >= len {
            return Ok(false);
        }
        reader.seek(SeekFrom::Start(end))?;
        has_attributes = true;
    }
}

impl ActiveWriteJob {
    fn start(
        mut request: WriteRequest,
        dag: &Dag,
        base_ctx: &EvalContext,
        cancel: Arc<AtomicBool>,
        events: &Sender<KernelEvent>,
    ) -> Result<Self, String> {
        let knobs = dag
            .node(request.node)
            .ok_or_else(|| format!("Write node #{} not found in graph", request.node.0))?
            .knobs
            .clone();
        let exporter = base_ctx
            .get::<ContextFrameExporter>()
            .cloned()
            .or_else(|| {
                let legacy = base_ctx.get::<FrameExporter>()?.clone();
                Some(ContextFrameExporter(Arc::new(
                    move |packet, knobs, _, time| (legacy.0)(packet, knobs, time),
                )))
            })
            .ok_or_else(|| "no FrameExporter registered in EvalContext".to_string())?;
        request.step = request.step.max(1);
        request.last = request.last.max(request.first);
        // FrameExporter and Time use f64. Keep integer filenames distinct.
        const MAX_EXACT_FRAME: i64 = 1 << 53;
        if request.first < -MAX_EXACT_FRAME || request.last > MAX_EXACT_FRAME {
            return Err("Write frame numbers must be exactly representable as f64".into());
        }
        let count =
            (i128::from(request.last) - i128::from(request.first)) / i128::from(request.step) + 1;
        let total_frames = usize::try_from(count)
            .map_err(|_| "Write frame count exceeds platform limits".to_string())?;
        let resolver = if request.skip_existing {
            base_ctx
                .get::<ContextFramePathResolver>()
                .cloned()
                .or_else(|| {
                    let legacy = base_ctx.get::<FramePathResolver>()?.clone();
                    Some(ContextFramePathResolver(Arc::new(move |knobs, _, time| {
                        (legacy.0)(knobs, time)
                    })))
                })
        } else {
            None
        };

        // Export owns a context snapshot. The live Viewer ROI remains on
        // base_ctx throughout, including edits made during an export.
        let mut context = base_ctx.clone();
        context.remove::<ViewportRoi>();
        context.remove::<ClipOutputToFormat>();
        context.insert(ProxyScale(ProxyScale::sanitized(request.proxy_scale)));
        context.insert(RenderForExport);
        context.insert(crate::types::WriteCancelFlag(cancel));
        let _ = events.send(KernelEvent::WriteStarted {
            node: request.node,
            total_frames,
            first: request.first,
            last: request.last,
            step: request.step,
        });
        Ok(Self {
            next_frame: request.first,
            request,
            knobs,
            exporter,
            resolver,
            context,
            total_frames,
            frames_written: 0,
            frames_skipped: 0,
            last_path: None,
        })
    }

    fn tick(
        &mut self,
        dag: &mut Dag,
        governor: &MemoryGovernor,
        epoch: &RenderEpoch,
        cancel: &AtomicBool,
        events: &Sender<KernelEvent>,
    ) -> Option<WriteOutcome> {
        if cancel.load(Ordering::SeqCst) {
            return Some(WriteOutcome::Cancelled);
        }

        let frame = self.next_frame;
        let time = frame as f64;
        self.context.insert(Time(time));
        let start = Instant::now();
        let existing = self
            .resolver
            .as_ref()
            .map(|resolver| (resolver.0)(&self.knobs, &self.context, time))
            .filter(|path| {
                path.is_file()
                    && self.context.get::<ExrHeaderValidator>().map_or_else(
                        || probe_exr_header(path).unwrap_or(false),
                        |validator| (validator.0)(path),
                    )
            });
        let (path, skipped, frame_ms) = if let Some(path) = existing {
            self.frames_skipped += 1;
            (path, true, 0.0)
        } else {
            dag.clear_cache();
            let current_epoch = epoch.bump();
            // Check after bumping as well, so a concurrent cancellation cannot
            // be masked by the frame starting with a newer epoch.
            if cancel.load(Ordering::SeqCst) {
                return Some(WriteOutcome::Cancelled);
            }
            let result = dag.evaluate_pull(
                self.request.node,
                &self.context,
                governor,
                epoch,
                current_epoch,
            );
            if cancel.load(Ordering::SeqCst) {
                return Some(WriteOutcome::Cancelled);
            }
            let packet = match result {
                Ok(packet) => packet,
                // Other live messages can bump the shared Viewer epoch.
                // Poll the queue and retry this frame if the job survives.
                Err(NodeError::Preempted) => return None,
                Err(error) => return Some(WriteOutcome::Failed(error.to_string())),
            };
            match (self.exporter.0)(&packet, &self.knobs, &self.context, time) {
                Ok(path) => {
                    self.frames_written += 1;
                    self.last_path = Some(path.clone());
                    (path, false, start.elapsed().as_secs_f64() * 1000.0)
                }
                Err(NodeError::Cancelled) => return Some(WriteOutcome::Cancelled),
                Err(error) => return Some(WriteOutcome::Failed(error.to_string())),
            }
        };

        let completed_frames = self.frames_written + self.frames_skipped;
        let _ = events.send(KernelEvent::WriteProgress {
            node: self.request.node,
            frame,
            completed_frames,
            total_frames: self.total_frames,
            skipped,
            path: path.clone(),
            frame_ms,
        });
        let legacy_frame =
            |value: i64| value.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        let _ = events.send(KernelEvent::WriteFrameRendered {
            node: self.request.node,
            frame: legacy_frame(frame),
            first: legacy_frame(self.request.first),
            last: legacy_frame(self.request.last),
            path,
        });
        if cancel.load(Ordering::SeqCst) {
            Some(WriteOutcome::Cancelled)
        } else if completed_frames == self.total_frames {
            Some(WriteOutcome::Completed)
        } else {
            self.next_frame += self.request.step;
            None
        }
    }

    fn finish(
        self,
        outcome: WriteOutcome,
        dag: &mut Dag,
        events: &Sender<KernelEvent>,
        governor: &MemoryGovernor,
    ) {
        dag.clear_cache();
        let node = self.request.node;
        let completed = KernelEvent::WriteCompleted {
            node,
            frames_written: self.frames_written,
            last_path: self.last_path.clone(),
        };
        match outcome {
            WriteOutcome::Completed => {
                let _ = events.send(completed);
            }
            WriteOutcome::Cancelled => {
                let _ = events.send(KernelEvent::WriteCancelled {
                    node,
                    frames_written: self.frames_written,
                    frames_skipped: self.frames_skipped,
                    last_path: self.last_path,
                });
            }
            WriteOutcome::Failed(error) => {
                let frame = self.next_frame;
                let message = format!("Write failed at frame {frame}: {error}");
                let _ = events.send(KernelEvent::WriteFailed {
                    node,
                    frame,
                    frames_written: self.frames_written,
                    frames_skipped: self.frames_skipped,
                    message: message.clone(),
                });
                let _ = events.send(KernelEvent::ScriptError { message });
                // Existing ExecuteWriteNode consumers use this to close out
                // the legacy request even after a partial failure.
                if self.request.legacy {
                    let _ = events.send(completed);
                }
            }
        }
        let _ = events.send(KernelEvent::MemoryStats {
            allocated_bytes: governor.allocated_bytes(),
            max_bytes: governor.max_bytes(),
        });
    }
}

fn track_default_position(index: usize) -> [f32; 2] {
    const DEFAULTS: [[f32; 2]; 4] = [
        [128.0, 128.0],
        [384.0, 128.0],
        [384.0, 384.0],
        [128.0, 384.0],
    ];
    DEFAULTS.get(index).copied().unwrap_or([128.0, 128.0])
}

fn track_bool_knob(knobs: &KnobTable, name: &str, default: bool) -> bool {
    match knobs.get(name) {
        Some(KnobValue::Bool(value)) => *value,
        _ => default,
    }
}

fn track_float_knob(knobs: &KnobTable, name: &str, default: f32) -> f32 {
    match knobs.get(name) {
        Some(KnobValue::Float(value)) => *value as f32,
        Some(KnobValue::Int(value)) => *value as f32,
        _ => default,
    }
}

fn track_text_knob(knobs: &KnobTable, name: &str, default: &str) -> String {
    match knobs.get(name) {
        Some(KnobValue::Text(value)) => value.clone(),
        _ => default.to_string(),
    }
}

fn track_color_knob(knobs: &KnobTable, name: &str, default: [f32; 4]) -> [f32; 4] {
    match knobs.get(name) {
        Some(KnobValue::Color(value)) => *value,
        _ => default,
    }
}

fn sanitize_track_proxy(scale: f32) -> f32 {
    if scale.is_finite() {
        scale.clamp(0.125, 1.0)
    } else {
        1.0
    }
}

fn track_frames(direction: TrackDirection, start_frame: i64, end_frame: i64) -> Vec<i64> {
    match direction {
        TrackDirection::Forward => {
            if end_frame < start_frame {
                Vec::new()
            } else {
                (start_frame..=end_frame).collect()
            }
        }
        TrackDirection::Backward => {
            if end_frame > start_frame {
                Vec::new()
            } else {
                (end_frame..=start_frame).rev().collect()
            }
        }
        TrackDirection::StepForward => start_frame
            .checked_add(1)
            .map(|frame| vec![frame])
            .unwrap_or_default(),
        TrackDirection::StepBackward => start_frame
            .checked_sub(1)
            .map(|frame| vec![frame])
            .unwrap_or_default(),
    }
}

struct TrackJobRequest {
    node: NodeId,
    direction: TrackDirection,
    start_frame: i64,
    end_frame: i64,
    proxy_scale: f32,
}

#[derive(Debug, Clone)]
struct TrackJobTrack {
    index: usize,
    reference_position: [f32; 2],
    current_position: [f32; 2],
    pattern_half_size: [f32; 2],
    search_half_size: [f32; 2],
    positions: BTreeMap<i64, [f32; 2]>,
    confidence: f32,
}

enum TrackOutcome {
    Completed,
    Cancelled,
    Failed { frame: i64, message: String },
}

struct ActiveTrackJob {
    request: TrackJobRequest,
    upstream: NodeId,
    tracker: PatchTracker,
    context: EvalContext,
    proxy_scale: f32,
    frames: Vec<i64>,
    next_index: usize,
    frames_tracked: usize,
    tracks: Vec<TrackJobTrack>,
    channel: String,
    pattern_mode: String,
    min_confidence: f32,
    anchor_packet: Option<Arc<Packet>>,
    previous_packet: Option<Arc<Packet>>,
    anchor_ready: bool,
}

impl ActiveTrackJob {
    fn start(
        request: TrackJobRequest,
        dag: &Dag,
        base_ctx: &EvalContext,
        events: &Sender<KernelEvent>,
    ) -> Result<Self, String> {
        let node = dag
            .node(request.node)
            .ok_or_else(|| format!("Tracker node #{} not found in graph", request.node.0))?;
        if node.kind != "Tracker" {
            return Err(format!(
                "Node #{} is {} and cannot be tracked",
                request.node.0, node.kind
            ));
        }
        let tracker = base_ctx
            .get::<PatchTracker>()
            .cloned()
            .ok_or_else(|| "no PatchTracker registered in EvalContext".to_string())?;
        let upstream = dag
            .edges()
            .find(|edge| edge.to_node == request.node && edge.to_port == PortId(0))
            .map(|edge| edge.from_node)
            .ok_or_else(|| {
                format!(
                    "Tracker node #{} has no upstream input on port 0",
                    request.node.0
                )
            })?;
        let proxy_scale = sanitize_track_proxy(request.proxy_scale);
        let mut context = base_ctx.clone();
        context.remove::<ViewportRoi>();
        context.remove::<ClipOutputToFormat>();
        context.remove::<RenderForExport>();
        context.insert(ProxyScale(proxy_scale));
        let mut resolve_ctx = context.clone();
        resolve_ctx.insert(Time(request.start_frame as f64));
        let knobs = dag
            .resolve_node_knobs(request.node, &resolve_ctx)
            .map_err(|error| error.to_string())?;
        let channel = track_text_knob(&knobs, "track_channel", "luminance");
        let raw_pattern_mode = track_text_knob(&knobs, "pattern_mode", "keyframe");
        let pattern_mode = if raw_pattern_mode.trim().eq_ignore_ascii_case("every_frame") {
            "every_frame".to_string()
        } else {
            "keyframe".to_string()
        };
        let min_confidence = track_float_knob(&knobs, "min_confidence", 0.5);
        let mut tracks = Vec::new();
        for (index, default_position) in (0..4).zip([
            track_default_position(0),
            track_default_position(1),
            track_default_position(2),
            track_default_position(3),
        ]) {
            let track = index + 1;
            if !track_bool_knob(&knobs, &format!("track{track}_enable"), index == 0) {
                continue;
            }
            let default_color = [default_position[0], default_position[1], 0.0, 0.0];
            let reference = track_color_knob(&knobs, &format!("track{track}_ref"), default_color);
            let reference_position = [
                if reference[0].is_finite() {
                    reference[0]
                } else {
                    default_position[0]
                },
                if reference[1].is_finite() {
                    reference[1]
                } else {
                    default_position[1]
                },
            ];
            let current = track_color_knob(&knobs, &format!("track{track}"), default_color);
            let current_position = [
                if current[0].is_finite() {
                    current[0]
                } else {
                    reference_position[0]
                },
                if current[1].is_finite() {
                    current[1]
                } else {
                    reference_position[1]
                },
            ];
            let pattern = track_color_knob(
                &knobs,
                &format!("track{track}_pattern"),
                [16.0, 16.0, 0.0, 0.0],
            );
            let search = track_color_knob(
                &knobs,
                &format!("track{track}_search"),
                [40.0, 40.0, 0.0, 0.0],
            );
            let pattern_half_size = [
                if pattern[0].is_finite() {
                    pattern[0].abs()
                } else {
                    16.0
                },
                if pattern[1].is_finite() {
                    pattern[1].abs()
                } else {
                    16.0
                },
            ];
            let search_half_size = [
                if search[0].is_finite() {
                    search[0].abs()
                } else {
                    40.0
                },
                if search[1].is_finite() {
                    search[1].abs()
                } else {
                    40.0
                },
            ];
            let mut positions = BTreeMap::new();
            positions.insert(request.start_frame, current_position);
            tracks.push(TrackJobTrack {
                index: track,
                reference_position,
                current_position,
                pattern_half_size,
                search_half_size,
                positions,
                confidence: 1.0,
            });
        }
        if tracks.is_empty() {
            return Err(format!(
                "Tracker node #{} has no enabled tracks",
                request.node.0
            ));
        }
        let frames = track_frames(request.direction, request.start_frame, request.end_frame);
        let total_frames = frames.len();
        let _ = events.send(KernelEvent::TrackStarted {
            node: request.node,
            direction: request.direction,
            total_frames,
            start_frame: request.start_frame,
            end_frame: request.end_frame,
        });
        Ok(Self {
            request,
            upstream,
            tracker,
            context,
            proxy_scale,
            frames,
            next_index: 0,
            frames_tracked: 0,
            tracks,
            channel,
            pattern_mode,
            min_confidence,
            anchor_packet: None,
            previous_packet: None,
            anchor_ready: false,
        })
    }

    fn pull_frame(
        &mut self,
        frame: i64,
        dag: &mut Dag,
        governor: &MemoryGovernor,
        epoch: &RenderEpoch,
        cancel: &AtomicBool,
    ) -> Result<Option<Arc<Packet>>, String> {
        if cancel.load(Ordering::SeqCst) {
            return Ok(None);
        }
        let mut context = self.context.clone();
        context.insert(Time(frame as f64));
        dag.clear_cache();
        let current_epoch = epoch.bump();
        if cancel.load(Ordering::SeqCst) {
            return Ok(None);
        }
        match dag.evaluate_pull(self.upstream, &context, governor, epoch, current_epoch) {
            Ok(packet) => {
                if cancel.load(Ordering::SeqCst) {
                    Ok(None)
                } else {
                    Ok(Some(packet))
                }
            }
            Err(NodeError::Preempted) => Ok(None),
            Err(error) => Err(error.to_string()),
        }
    }

    fn tick(
        &mut self,
        dag: &mut Dag,
        governor: &MemoryGovernor,
        epoch: &RenderEpoch,
        cancel: &AtomicBool,
        events: &Sender<KernelEvent>,
    ) -> Option<TrackOutcome> {
        if cancel.load(Ordering::SeqCst) {
            return Some(TrackOutcome::Cancelled);
        }
        if self.frames.is_empty() {
            return Some(TrackOutcome::Completed);
        }
        if !self.anchor_ready {
            let start = self.request.start_frame;
            let pulled = self.pull_frame(start, dag, governor, epoch, cancel);
            match pulled {
                Ok(Some(packet)) => {
                    self.anchor_packet = Some(Arc::clone(&packet));
                    self.previous_packet = Some(packet);
                    self.anchor_ready = true;
                }
                Ok(None) => {
                    return if cancel.load(Ordering::SeqCst) {
                        Some(TrackOutcome::Cancelled)
                    } else {
                        None
                    };
                }
                Err(message) => {
                    return Some(TrackOutcome::Failed {
                        frame: start,
                        message,
                    });
                }
            }
            if cancel.load(Ordering::SeqCst) {
                return Some(TrackOutcome::Cancelled);
            }
        }
        let Some(&frame) = self.frames.get(self.next_index) else {
            return Some(TrackOutcome::Completed);
        };
        let target = if frame == self.request.start_frame {
            match self.anchor_packet.clone() {
                Some(packet) => packet,
                None => {
                    return Some(TrackOutcome::Failed {
                        frame,
                        message: "missing anchor frame".to_string(),
                    });
                }
            }
        } else {
            match self.pull_frame(frame, dag, governor, epoch, cancel) {
                Ok(Some(packet)) => packet,
                Ok(None) => {
                    return if cancel.load(Ordering::SeqCst) {
                        Some(TrackOutcome::Cancelled)
                    } else {
                        None
                    };
                }
                Err(message) => {
                    return Some(TrackOutcome::Failed { frame, message });
                }
            }
        };
        if cancel.load(Ordering::SeqCst) {
            return Some(TrackOutcome::Cancelled);
        }
        let every_frame = self.pattern_mode == "every_frame";
        let reference = if every_frame {
            self.previous_packet.clone()
        } else {
            self.anchor_packet.clone()
        };
        let Some(reference) = reference else {
            return Some(TrackOutcome::Failed {
                frame,
                message: "missing reference frame".to_string(),
            });
        };
        let callback = &self.tracker.0;
        let node = self.request.node;
        let channel = self.channel.clone();
        let pattern_mode = self.pattern_mode.clone();
        let min_confidence = self.min_confidence;
        let proxy_scale = self.proxy_scale;
        let mut matches = Vec::with_capacity(self.tracks.len());
        for (track_slot, track) in self.tracks.iter().enumerate() {
            let reference_position = if every_frame {
                track.current_position
            } else {
                track.reference_position
            };
            let spec = TrackPatchJobSpec {
                node,
                track: track.index,
                frame,
                pattern_mode: pattern_mode.clone(),
                reference_position,
                initial_guess: track.current_position,
                pattern_half_size: track.pattern_half_size,
                search_half_size: track.search_half_size,
                channel: channel.clone(),
                min_confidence,
                proxy_scale,
            };
            let matched = match callback(&reference, &target, &spec) {
                Ok(matched) => matched,
                Err(error) => {
                    return Some(TrackOutcome::Failed {
                        frame,
                        message: error.to_string(),
                    });
                }
            };
            if !matched.position[0].is_finite() || !matched.position[1].is_finite() {
                return Some(TrackOutcome::Failed {
                    frame,
                    message: format!("track {} returned non-finite coordinates", track.index),
                });
            }
            let confidence = if matched.confidence.is_finite() {
                matched.confidence.clamp(0.0, 1.0)
            } else {
                0.0
            };
            matches.push((
                track_slot,
                track.index,
                matched.position,
                confidence,
                matched.low_confidence,
            ));
        }
        if cancel.load(Ordering::SeqCst) {
            return Some(TrackOutcome::Cancelled);
        }
        self.next_index += 1;
        self.frames_tracked += 1;
        for (track_slot, track_index, position, confidence, low_confidence) in matches {
            if let Some(track) = self.tracks.get_mut(track_slot) {
                track.current_position = position;
                track.confidence = confidence;
                track.positions.insert(frame, position);
            }
            let _ = events.send(KernelEvent::TrackProgress {
                node,
                frame,
                track: track_index,
                completed_frames: self.frames_tracked,
                total_frames: self.frames.len(),
                position,
                confidence,
                low_confidence,
            });
        }
        if every_frame {
            self.previous_packet = Some(Arc::clone(&target));
        }
        if self.next_index >= self.frames.len() {
            Some(TrackOutcome::Completed)
        } else {
            None
        }
    }

    fn build_commit(&self, dag: &Dag) -> Option<UndoableCommand> {
        let node = dag.node(self.request.node)?;
        let mut commands = Vec::with_capacity(self.tracks.len() * 2);
        for track in &self.tracks {
            let knob_name = format!("track{}", track.index);
            let previous = node.curves.get(&knob_name).cloned().unwrap_or_default();
            let mut curves = previous.clone();
            while curves.len() < 4 {
                curves.push(AnimationCurve::new());
            }
            let base_color = match node.knobs.get(&knob_name) {
                Some(KnobValue::Color(color)) => *color,
                _ => [
                    track.current_position[0],
                    track.current_position[1],
                    0.0,
                    0.0,
                ],
            };
            for channel in 2..4 {
                if curves[channel].is_empty() {
                    curves[channel].set_key(
                        self.request.start_frame as f64,
                        f64::from(base_color[channel]),
                        InterpMode::Linear,
                    );
                }
            }
            for (frame, position) in &track.positions {
                curves[0].set_key(*frame as f64, f64::from(position[0]), InterpMode::Linear);
                curves[1].set_key(*frame as f64, f64::from(position[1]), InterpMode::Linear);
            }
            commands.push(UndoableCommand::SetKnobCurve {
                node: self.request.node,
                name: knob_name,
                curves,
                previous,
            });
            let confidence_knob = format!("track{}_confidence", track.index);
            let previous_confidence = node
                .knobs
                .get(&confidence_knob)
                .cloned()
                .unwrap_or(KnobValue::Float(1.0));
            commands.push(UndoableCommand::SetKnob {
                node: self.request.node,
                knob: confidence_knob,
                value: KnobValue::Float(f64::from(track.confidence)),
                previous: previous_confidence,
            });
        }
        if commands.is_empty() {
            None
        } else {
            // Wrap in an outer Batch so consecutive tracking commits never
            // coalesce into a single undo entry. The inner Batch holds the
            // actual knob edits; the outer wrapper prevents
            // `batches_share_knob_session` from matching pairwise SetKnob /
            // SetKnobCurve commands across jobs.
            Some(UndoableCommand::Batch(vec![UndoableCommand::Batch(
                commands,
            )]))
        }
    }

    fn failure_frame(&self) -> i64 {
        self.frames
            .get(self.next_index)
            .copied()
            .or_else(|| self.frames.last().copied())
            .unwrap_or(self.request.start_frame)
    }

    fn abort(self, events: &Sender<KernelEvent>) {
        let _ = events.send(KernelEvent::TrackCancelled {
            node: self.request.node,
            frames_tracked: self.frames_tracked,
        });
    }

    fn finish(
        self,
        outcome: TrackOutcome,
        dag: &mut Dag,
        undo: &mut UndoStack,
        events: &Sender<KernelEvent>,
        governor: &MemoryGovernor,
    ) -> (bool, bool) {
        let node = self.request.node;
        let frames_tracked = self.frames_tracked;
        let mut committed = false;
        let mut needs_render = false;
        if matches!(outcome, TrackOutcome::Completed | TrackOutcome::Cancelled)
            && frames_tracked > 0
            && !self.tracks.is_empty()
        {
            if let Some(command) = self.build_commit(dag) {
                if let Some(render) = apply_and_record(dag, undo, events, command) {
                    committed = true;
                    needs_render = render;
                } else {
                    let frame = self.failure_frame();
                    let _ = events.send(KernelEvent::TrackFailed {
                        node,
                        frame,
                        frames_tracked,
                        message: "could not commit tracking keyframes".to_string(),
                    });
                    let _ = events.send(KernelEvent::MemoryStats {
                        allocated_bytes: governor.allocated_bytes(),
                        max_bytes: governor.max_bytes(),
                    });
                    return (false, false);
                }
            }
        }
        match outcome {
            TrackOutcome::Completed => {
                let _ = events.send(KernelEvent::TrackCompleted {
                    node,
                    frames_tracked,
                });
            }
            TrackOutcome::Cancelled => {
                let _ = events.send(KernelEvent::TrackCancelled {
                    node,
                    frames_tracked,
                });
            }
            TrackOutcome::Failed { frame, message } => {
                let _ = events.send(KernelEvent::TrackFailed {
                    node,
                    frame,
                    frames_tracked,
                    message,
                });
            }
        }
        let _ = events.send(KernelEvent::MemoryStats {
            allocated_bytes: governor.allocated_bytes(),
            max_bytes: governor.max_bytes(),
        });
        (needs_render, committed)
    }
}

type PlaybackKey = (NodeId, i64, u64, Option<OpHash>);

struct PlaybackRamCache {
    packets: HashMap<PlaybackKey, (Arc<Packet>, u64, usize)>,
    clock: u64,
    max_frames: usize,
    max_bytes: usize,
    cached_bytes: usize,
    graph_generation: u64,
}

impl PlaybackRamCache {
    fn new(governor: &MemoryGovernor) -> Self {
        const DEFAULT_MAX_BYTES: usize = 512 * 1024 * 1024;
        let cap = governor.max_bytes();
        let budget = if cap == usize::MAX {
            DEFAULT_MAX_BYTES
        } else {
            (cap / 2).clamp(16 * 1024 * 1024, DEFAULT_MAX_BYTES)
        };
        Self::with_limits(128, budget)
    }

    fn with_limits(max_frames: usize, max_bytes: usize) -> Self {
        Self {
            packets: HashMap::new(),
            clock: 0,
            max_frames,
            max_bytes,
            cached_bytes: 0,
            graph_generation: 0,
        }
    }

    fn invalidate(&mut self, events: &Sender<KernelEvent>) {
        self.graph_generation = self.graph_generation.saturating_add(1);
        self.clear();
        self.publish(events);
    }

    fn clear(&mut self) {
        self.packets.clear();
        self.clock = 0;
        self.cached_bytes = 0;
    }

    fn key(&self, dag: &Dag, target: Option<NodeId>, context: &EvalContext) -> Option<PlaybackKey> {
        let time = context.time()?;
        let rounded = time.round();
        if (time - rounded).abs() <= 1e-6 && rounded.abs() <= (1_u64 << 53) as f64 {
            let target = target?;
            // A Viewer cache hit otherwise skips the DAG's external-file fingerprint.
            let hash = if dag.nodes().any(|node| node.kind == "CubeLUT") {
                Some(dag.compute_op_hash(target, context).ok()?)
            } else {
                None
            };
            Some((target, rounded as i64, self.graph_generation, hash))
        } else {
            None
        }
    }

    fn get(&mut self, key: PlaybackKey) -> Option<Arc<Packet>> {
        let (packet, recency, _) = self.packets.get_mut(&key)?;
        self.clock += 1;
        *recency = self.clock;
        Some(Arc::clone(packet))
    }

    fn evict_oldest(&mut self) -> bool {
        let Some(key) = self
            .packets
            .iter()
            .min_by_key(|(_, (_, recency, _))| *recency)
            .map(|(key, _)| *key)
        else {
            return false;
        };
        self.remove(key);
        true
    }

    fn remove(&mut self, key: PlaybackKey) {
        if let Some((_, _, bytes)) = self.packets.remove(&key) {
            self.cached_bytes -= bytes;
        }
    }

    fn admits(&self, entry_bytes: usize) -> bool {
        self.max_frames > 0 && entry_bytes <= self.max_bytes
    }

    fn insert(&mut self, key: PlaybackKey, packet: Arc<Packet>) {
        let entry_bytes = packet.estimated_bytes();
        if !self.admits(entry_bytes) {
            return;
        }
        self.remove(key);
        // Compare against the remaining budget to avoid overflowing the sum.
        while self.packets.len() >= self.max_frames
            || self.cached_bytes > self.max_bytes - entry_bytes
        {
            if !self.evict_oldest() {
                break;
            }
        }
        self.clock += 1;
        self.packets.insert(key, (packet, self.clock, entry_bytes));
        self.cached_bytes += entry_bytes;
    }

    fn make_headroom(&mut self, governor: &MemoryGovernor) -> bool {
        let cap = governor.max_bytes();
        let limit = (cap / 10) * 7 + ((cap % 10) * 7) / 10;
        while cap != usize::MAX && governor.allocated_bytes() > limit {
            if !self.evict_oldest() {
                return false;
            }
        }
        true
    }

    fn publish(&self, events: &Sender<KernelEvent>) {
        let mut frames: Vec<_> = self.packets.keys().map(|key| key.1).collect();
        frames.sort_unstable();
        frames.dedup();
        let _ = events.send(KernelEvent::PlaybackCacheUpdated(frames));
    }
}

fn invalidates_playback(message: &KernelMessage) -> bool {
    match message {
        KernelMessage::Execute(command) => !command.is_layout_only(),
        KernelMessage::PreviewKnobCurve { .. }
        | KernelMessage::PreviewKnob { .. }
        | KernelMessage::Undo
        | KernelMessage::Redo
        | KernelMessage::RouteNukeViewer { .. }
        | KernelMessage::NewScript
        | KernelMessage::ReplaceDag { .. }
        | KernelMessage::SetBaseContext(_)
        | KernelMessage::SetProjectSettings { .. }
        | KernelMessage::SetProxyScale(_)
        | KernelMessage::TriggerRender
        | KernelMessage::ReloadNode { .. }
        | KernelMessage::PurgeCache => true,
        _ => false,
    }
}

/// Returns `true` when a message should abort an in-progress tracking job.
///
/// Layout-only edits (e.g. `MoveNode`) cannot change pixels, so they must not
/// cancel a tracking job; only edits that alter pixel data abort tracking.
fn should_abort_tracking(message: &KernelMessage) -> bool {
    match message {
        KernelMessage::Shutdown
        | KernelMessage::Undo
        | KernelMessage::Redo
        | KernelMessage::NewScript
        | KernelMessage::ReplaceDag { .. }
        | KernelMessage::ReloadNode { .. }
        | KernelMessage::SetBaseContext(_)
        | KernelMessage::SetProjectSettings { .. } => true,
        KernelMessage::Execute(command) => !command.is_layout_only(),
        _ => false,
    }
}

#[derive(Default)]
struct SecondaryViewer {
    node: Option<NodeId>,
    roi: Option<ViewportRoi>,
    proxy: ProxyScale,
    dirty: bool,
}

impl SecondaryViewer {
    fn clear_frame(&self, epoch: u64, graph_revision: u64, frames: &Sender<FrameNotification>) {
        let mut frame = FrameNotification::cleared(None, epoch);
        frame.proxy_scale = self.proxy.0;
        frame.graph_revision = graph_revision;
        let _ = frames.send(frame);
    }

    #[allow(clippy::too_many_arguments)]
    fn publish(
        &mut self,
        dag: &mut Dag,
        base: &EvalContext,
        governor: &MemoryGovernor,
        epoch: &RenderEpoch,
        primary: Option<&(NodeId, std::sync::Weak<Packet>, u64)>,
        frames: &Sender<FrameNotification>,
        graph_revision: u64,
    ) {
        let Some(node) = self.node.filter(|_| self.dirty) else {
            return;
        };
        let current = epoch.current();
        let proxy = self.proxy.0;
        let shared = primary
            .filter(|(target, _, primary_epoch)| {
                *primary_epoch == current
                    && *target == node
                    && proxy == base.proxy_scale()
                    && self.roi == base.viewport_roi()
            })
            .and_then(|(_, packet, _)| packet.upgrade());
        let packet = if let Some(packet) = shared {
            packet
        } else {
            let mut context = base.clone();
            context.insert(ProxyScale(proxy));
            context.remove::<ViewportRoi>();
            if let Some(roi) = self.roi {
                context.insert(roi);
            }
            context.insert(ClipOutputToFormat);
            let result = dag.evaluate_pull_with_origin(node, &context, governor, epoch, current);
            // Viewer 2 owns its failures and timings, independently of Viewer 1.
            dag.take_perf_samples();
            match result {
                Ok(packet) => packet,
                Err((_, NodeError::Preempted)) => return,
                Err(_) => Arc::new(Packet::new()),
            }
        };
        if epoch.is_current(current) {
            self.dirty = false;
            let _ = frames.send(FrameNotification {
                node: Some(node),
                epoch: current,
                proxy_scale: proxy,
                packet,
                viewport_roi: self.roi,
                graph_revision,
            });
        }
    }
}

fn remember_primary_frame(
    frame: &FrameNotification,
    epoch: u64,
) -> Option<(NodeId, std::sync::Weak<Packet>, u64)> {
    frame
        .node
        .filter(|_| !frame.is_cleared())
        .map(|node| (node, Arc::downgrade(&frame.packet), epoch))
}

#[allow(clippy::too_many_arguments)]
fn kernel_loop(
    messages: Receiver<KernelMessage>,
    events: Sender<KernelEvent>,
    frames: Sender<FrameNotification>,
    secondary_frames: Sender<FrameNotification>,
    governor: MemoryGovernor,
    epoch: RenderEpoch,
    write_cancel: &WriteCancellation,
    track_cancel: &WriteCancellation,
) {
    let mut undo = UndoStack::new();
    let mut dag = Dag::new();
    let mut base_ctx = EvalContext::new();
    let mut viewer_node: Option<NodeId> = None;
    let mut displayed_target: Option<NodeId> = None;
    let mut wipe_node = None;
    let mut secondary = SecondaryViewer::default();
    let mut last_primary = None;
    let mut render_dirty = false;
    // Authoritative graph revision: incremented only on pixel-changing graph
    // edits and stamped on every frame the kernel emits. The UI uses this
    // instead of its own optimistic counter so retained exterior pixels from
    // a previous graph revision are invalidated.
    let mut graph_revision: u64 = 0;
    let mut active_write: Option<ActiveWriteJob> = None;
    let mut active_track: Option<ActiveTrackJob> = None;
    let mut viewer_preempted = false;
    let mut playback = PlaybackRamCache::new(&governor);

    loop {
        // Idle kernels sleep. Export ticks and Viewer retries first poll all
        // queued work without waiting for a new message.
        let mut pending = if active_write.is_some()
            || active_track.is_some()
            || viewer_preempted
            || render_dirty
            || secondary.dirty
        {
            Vec::new()
        } else if let Ok(first) = messages.recv() {
            vec![first]
        } else {
            break;
        };
        pending.extend(messages.try_iter());
        let mut shutdown = false;
        while !pending.is_empty() {
            for message in coalesce_batch(std::mem::take(&mut pending)) {
                match message {
                    KernelMessage::SetSecondaryViewerNode(node) => {
                        secondary.node = node;
                        secondary.roi = None;
                        secondary.dirty = node.is_some();
                        if node.is_none() {
                            secondary.clear_frame(
                                epoch.current(),
                                graph_revision,
                                &secondary_frames,
                            );
                        }
                        continue;
                    }
                    KernelMessage::SetSecondaryViewerRoi(roi) => {
                        if secondary.roi != roi {
                            secondary.roi = roi;
                            secondary.dirty = secondary.node.is_some();
                        }
                        continue;
                    }
                    KernelMessage::SetSecondaryViewerProxy(scale) => {
                        let scale = ProxyScale::sanitized(scale);
                        if secondary.proxy.0 != scale {
                            secondary.proxy = ProxyScale(scale);
                            secondary.roi = None;
                            secondary.dirty = secondary.node.is_some();
                        }
                        continue;
                    }
                    _ => {}
                }
                if let KernelMessage::SetWipeNode(target) = message {
                    if wipe_node != target {
                        wipe_node = target;
                        if target.is_some() {
                            render_dirty = true;
                        } else {
                            let _ = events.send(KernelEvent::WipeFrameReady {
                                node: None,
                                epoch: epoch.current(),
                                proxy_scale: base_ctx.proxy_scale(),
                                packet: Arc::new(Packet::new()),
                            });
                        }
                    }
                    continue;
                }
                if matches!(
                    message,
                    KernelMessage::NewScript | KernelMessage::ReplaceDag { .. }
                ) {
                    wipe_node = None;
                    if secondary.node.take().is_some() {
                        secondary.clear_frame(epoch.current(), graph_revision, &secondary_frames);
                    }
                    secondary.roi = None;
                    secondary.dirty = false;
                }
                let old_target = viewer_node;
                let old_roi = base_ctx.viewport_roi();
                let check_dir = matches!(
                    &message,
                    KernelMessage::SetProjectDir(_) | KernelMessage::SaveScript { .. }
                );
                let old_dir =
                    check_dir.then(|| base_ctx.project_dir().map(std::path::Path::to_path_buf));
                let was_writing = active_write.is_some();
                let invalidate = invalidates_playback(&message);
                let reloaded = matches!(&message, KernelMessage::ReloadNode { .. });
                apply_kernel_message(
                    &mut dag,
                    &mut undo,
                    &events,
                    &mut viewer_node,
                    &mut displayed_target,
                    &mut base_ctx,
                    &epoch,
                    &governor,
                    &frames,
                    &mut render_dirty,
                    &mut graph_revision,
                    &mut shutdown,
                    &mut active_write,
                    &mut active_track,
                    &mut playback,
                    write_cancel,
                    track_cancel,
                    message,
                );
                if old_target != viewer_node {
                    base_ctx.remove::<ViewportRoi>();
                }
                if invalidate
                    || old_target != viewer_node
                    || old_roi != base_ctx.viewport_roi()
                    || old_dir
                        .as_ref()
                        .is_some_and(|dir| dir.as_deref() != base_ctx.project_dir())
                    || (!was_writing && active_write.is_some())
                {
                    playback.invalidate(&events);
                }
                if reloaded {
                    let _ = events.send(KernelEvent::MemoryStats {
                        allocated_bytes: governor.allocated_bytes(),
                        max_bytes: governor.max_bytes(),
                    });
                }
                if shutdown {
                    break;
                }
            }
            if shutdown {
                break;
            }
            pending.extend(messages.try_iter());
        }
        if shutdown {
            break;
        }

        if let Some(job) = active_write.as_mut() {
            if let Some(outcome) =
                job.tick(&mut dag, &governor, &epoch, &write_cancel.flag, &events)
                && let Some(job) = active_write.take()
            {
                job.finish(outcome, &mut dag, &events, &governor);
                render_dirty = true;
            }
            continue;
        }

        if let Some(job) = active_track.as_mut() {
            if let Some(outcome) =
                job.tick(&mut dag, &governor, &epoch, &track_cancel.flag, &events)
                && let Some(job) = active_track.take()
            {
                let (needs_render, committed) =
                    job.finish(outcome, &mut dag, &mut undo, &events, &governor);
                if needs_render {
                    render_dirty = true;
                }
                if committed {
                    graph_revision = graph_revision.wrapping_add(1);
                    playback.invalidate(&events);
                }
            }
            continue;
        }

        if !render_dirty {
            viewer_preempted = false;
            secondary.publish(
                &mut dag,
                &base_ctx,
                &governor,
                &epoch,
                last_primary.as_ref(),
                &secondary_frames,
                graph_revision,
            );
            continue;
        }
        last_primary = None;
        secondary.dirty |= secondary.node.is_some();
        render_dirty = false;
        let start = Instant::now();
        // A private epoch on retry avoids starving the Viewer under rapid edits.
        let shared_epoch = epoch.current();
        let retry_epoch = viewer_preempted.then(RenderEpoch::new);
        let viewer_epoch = retry_epoch.as_ref().unwrap_or(&epoch);
        let key = playback.key(&dag, viewer_node, &base_ctx);
        if let Some(key) = key
            && let Some(packet) = playback.get(key)
        {
            dag.note_viewer_time(&base_ctx);
            let mut frame = FrameNotification::frame(key.0, viewer_epoch.bump(), packet)
                .with_viewport_roi(base_ctx.viewport_roi())
                .with_graph_revision(graph_revision);
            frame.proxy_scale = base_ctx.proxy_scale();
            displayed_target = Some(key.0);
            viewer_preempted = false;
            let _ = events.send(KernelEvent::NodeErrors(Vec::new()));
            if let Some(target) = wipe_node {
                viewer_preempted = !render_wipe(
                    &mut dag,
                    target,
                    &base_ctx,
                    &governor,
                    viewer_epoch,
                    frame.epoch,
                    &events,
                );
                render_dirty |= viewer_preempted;
            }
            if !viewer_preempted {
                last_primary = remember_primary_frame(
                    &frame,
                    retry_epoch.as_ref().map_or(frame.epoch, |_| shared_epoch),
                );
                let _ = frames.send(frame);
                secondary.publish(
                    &mut dag,
                    &base_ctx,
                    &governor,
                    &epoch,
                    last_primary.as_ref(),
                    &secondary_frames,
                    graph_revision,
                );
            }
            continue;
        }
        let previous_len = playback.packets.len();
        playback.make_headroom(&governor);
        if playback.packets.len() != previous_len {
            playback.publish(&events);
        }
        let frame = match render_viewer(
            &mut dag,
            &mut viewer_node,
            &mut displayed_target,
            &base_ctx,
            &governor,
            viewer_epoch,
            &events,
        ) {
            RenderOutcome::Frame(mut notification) => {
                notification.graph_revision = graph_revision;
                if let Some(key) = key
                    && !notification.is_cleared()
                {
                    if playback.admits(notification.packet.estimated_bytes())
                        && playback.make_headroom(&governor)
                    {
                        playback.insert(key, Arc::clone(&notification.packet));
                    }
                    playback.publish(&events);
                }
                Some(notification)
            }
            RenderOutcome::Unchanged => None,
            RenderOutcome::Preempted => {
                viewer_preempted = true;
                continue;
            }
        };
        if let Some(target) = wipe_node
            && !render_wipe(
                &mut dag,
                target,
                &base_ctx,
                &governor,
                viewer_epoch,
                frame
                    .as_ref()
                    .map_or_else(|| viewer_epoch.current(), |frame| frame.epoch),
                &events,
            )
        {
            viewer_preempted = true;
            render_dirty = true;
            continue;
        }
        if let Some(frame) = frame {
            last_primary = remember_primary_frame(
                &frame,
                retry_epoch.as_ref().map_or(frame.epoch, |_| shared_epoch),
            );
            let _ = frames.send(frame);
        }
        secondary.publish(
            &mut dag,
            &base_ctx,
            &governor,
            &epoch,
            last_primary.as_ref(),
            &secondary_frames,
            graph_revision,
        );
        viewer_preempted = false;
        let _ = events.send(KernelEvent::MemoryStats {
            allocated_bytes: governor.allocated_bytes(),
            max_bytes: governor.max_bytes(),
        });
        // Yield to the UI when sharing an integrated GPU.
        thread::sleep(
            Duration::from_millis(16)
                .saturating_sub(start.elapsed())
                .max(Duration::from_millis(2)),
        );
    }
}

fn render_wipe(
    dag: &mut Dag,
    node: NodeId,
    context: &EvalContext,
    governor: &MemoryGovernor,
    epoch: &RenderEpoch,
    frame_epoch: u64,
    events: &Sender<KernelEvent>,
) -> bool {
    if !epoch.is_current(frame_epoch) {
        return false;
    }
    let mut context = context.clone();
    context.insert(ClipOutputToFormat);
    let packet = match dag.evaluate_pull_with_origin(node, &context, governor, epoch, frame_epoch) {
        Ok(packet) => packet,
        Err((_, NodeError::Preempted)) => return false,
        Err(_) => Arc::new(Packet::new()),
    };
    let _ = events.send(KernelEvent::PerfSnapshot(dag.take_perf_samples()));
    if !epoch.is_current(frame_epoch) {
        return false;
    }
    let _ = events.send(KernelEvent::WipeFrameReady {
        node: Some(node),
        epoch: frame_epoch,
        proxy_scale: context.proxy_scale(),
        packet,
    });
    true
}

fn is_media_node(kind: &str) -> bool {
    matches!(kind, "Read" | "Write" | "CubeLUT")
}

/// Mirrors tanova-io's lexical, two-parent-hop policy without a kernel I/O dependency.
fn rebase_relative_media_path(raw: &str, old: &Path, new: &Path) -> Option<String> {
    let path = Path::new(raw);
    let foreign_absolute = raw.starts_with('/')
        || raw.starts_with(r"\\")
        || matches!(raw.as_bytes(), [drive, b':', b'/' | b'\\', ..] if drive.is_ascii_alphabetic());
    if raw.trim().is_empty() || path.is_absolute() || foreign_absolute || old == new {
        return None;
    }
    let normalize = |path: &Path| -> Option<PathBuf> {
        let absolute = std::path::absolute(path).ok()?;
        let mut normalized = PathBuf::new();
        for component in absolute.components() {
            match component {
                Component::CurDir => {}
                Component::ParentDir => {
                    normalized.pop();
                }
                _ => normalized.push(component.as_os_str()),
            }
        }
        Some(normalized)
    };
    let old = normalize(old)?;
    let new = normalize(new)?;
    if old == new {
        return None;
    }
    let media = normalize(&old.join(path))?;
    let shared = media.components().zip(new.components()).take_while(|(a, b)| {
        a == b || matches!((a, b), (Component::Prefix(a), Component::Prefix(b))
            if a.as_os_str().to_string_lossy().eq_ignore_ascii_case(&b.as_os_str().to_string_lossy()))
    }).count();
    let hops = new.components().count().saturating_sub(shared);
    if shared == 0 || hops > 2 {
        return Some(media.to_string_lossy().into_owned());
    }
    let parts: Vec<_> = std::iter::repeat_n("..".into(), hops)
        .chain(
            media
                .components()
                .skip(shared)
                .map(|part| part.as_os_str().to_string_lossy()),
        )
        .collect();
    Some(if parts.is_empty() {
        ".".into()
    } else {
        parts.join("/")
    })
}

#[cfg(test)]
#[test]
fn media_rebase_preserves_sequences_and_foreign_absolute_paths() {
    let root = std::env::temp_dir().join("tanova-kernel-rebase");
    let old = root.join("source");
    let sibling = root.join("destination");
    for filename in ["shot.%04d.exr", "shot.####.exr"] {
        let pattern = format!("plates/{filename}");
        assert_eq!(
            rebase_relative_media_path(&format!("./unused/../{pattern}"), &old, &sibling),
            Some(format!("../source/{pattern}"))
        );
        assert_eq!(
            rebase_relative_media_path(&pattern, &old, &old.join("nested")),
            Some(format!("../{pattern}"))
        );
        let deep = sibling.join("nested");
        assert_eq!(
            rebase_relative_media_path(&pattern, &old, &deep),
            Some(format!("../../source/{pattern}"))
        );
        assert_eq!(
            rebase_relative_media_path(&pattern, &old, &deep.join("deeper")),
            Some(
                old.join("plates")
                    .join(filename)
                    .to_string_lossy()
                    .into_owned()
            )
        );
    }
    for absolute in [
        r"C:\plates\shot.%04d.exr",
        "D:/shot.####.exr",
        r"\\server\share\plate.exr",
        "/mnt/plates/shot.exr",
    ] {
        assert_eq!(
            rebase_relative_media_path(absolute, &old, &sibling),
            None,
            "{absolute}"
        );
    }
}

#[cfg(test)]
#[test]
fn group_metadata_undo_and_failed_batch_restore_the_previous_state() {
    let mut dag = Dag::new();
    let id = NodeId(1);
    dag.add_node(id, "Group").expect("Group");
    let original = dag.node_mut(id).expect("Group node");
    original.raw_group_body = Some("old body".into());
    original.group_input_count = 2;
    let edit = UndoableCommand::SetGroupMetadata {
        id,
        raw_group_body: None,
        group_input_count: 4,
    };
    let applied = dag.apply_command(edit.clone()).expect("metadata update");
    assert_eq!(dag.node(id).expect("Group").group_input_count, 4);
    assert!(dag.raw_group_body(id).is_none());
    dag.undo_command(&applied).expect("metadata undo");
    assert_eq!(dag.raw_group_body(id), Some("old body"));
    assert_eq!(dag.node(id).expect("Group").group_input_count, 2);

    let failing = UndoableCommand::MoveNode {
        id: NodeId(2),
        from_x: 0.0,
        from_y: 0.0,
        to_x: 1.0,
        to_y: 1.0,
    };
    assert!(
        dag.apply_command(UndoableCommand::Batch(vec![edit, failing]))
            .is_err()
    );
    assert_eq!(dag.raw_group_body(id), Some("old body"));
    assert_eq!(dag.node(id).expect("Group").group_input_count, 2);
}

fn rebase_file_value(value: &KnobValue, old: &Path, new: &Path) -> Option<KnobValue> {
    let KnobValue::Text(raw) = value else {
        return None;
    };
    let rebased = rebase_relative_media_path(raw, old, new)?;
    (rebased != *raw).then_some(KnobValue::Text(rebased))
}

fn rebase_file_expression(raw: &str, old: &Path, new: &Path) -> Option<String> {
    let (prefix, body) = match raw.strip_prefix('=') {
        Some(body) => ("=", body),
        None => ("", raw),
    };
    let rebased = rebase_relative_media_path(body, old, new)?;
    Some(format!("{prefix}{rebased}"))
}

fn rebase_save_history(undo: &mut UndoStack, dag: &Dag, old: &Path, new: &Path) {
    use std::collections::HashSet;

    fn record_media_nodes(command: &UndoableCommand, ids: &mut HashSet<NodeId>) {
        match command {
            UndoableCommand::Batch(commands) => {
                for command in commands {
                    record_media_nodes(command, ids);
                }
            }
            UndoableCommand::AddNode { id, kind, .. }
            | UndoableCommand::RemoveNode { id, kind, .. }
            | UndoableCommand::RestoreNode { id, kind, .. }
                if is_media_node(kind) =>
            {
                ids.insert(*id);
            }
            _ => {}
        }
    }

    fn rebase_command(
        command: &mut UndoableCommand,
        ids: &HashSet<NodeId>,
        old: &Path,
        new: &Path,
    ) {
        match command {
            UndoableCommand::Batch(commands) => {
                for command in commands {
                    rebase_command(command, ids, old, new);
                }
            }
            UndoableCommand::SetKnob {
                node,
                knob,
                value,
                previous,
            } if knob == "file" && ids.contains(node) => {
                for current in [value, previous] {
                    if let Some(rebased) = rebase_file_value(current, old, new) {
                        *current = rebased;
                    }
                }
            }
            UndoableCommand::SetKnobExpression {
                node,
                knob,
                expression,
                previous,
            } if knob == "file" && ids.contains(node) => {
                for current in [expression, previous].into_iter().flatten() {
                    if let Some(rebased) = rebase_file_expression(current, old, new) {
                        *current = rebased;
                    }
                }
            }
            UndoableCommand::RemoveNode {
                kind,
                knobs,
                expressions,
                ..
            }
            | UndoableCommand::RestoreNode {
                kind,
                knobs,
                expressions,
                ..
            } if is_media_node(kind) => {
                if let Some(rebased) = knobs
                    .get("file")
                    .and_then(|value| rebase_file_value(value, old, new))
                {
                    knobs.insert("file", rebased);
                }
                if let Some(rebased) = expressions
                    .get("file")
                    .and_then(|value| rebase_file_expression(value, old, new))
                {
                    expressions.insert("file".to_string(), rebased);
                }
            }
            _ => {}
        }
    }

    let mut ids: HashSet<_> = dag
        .nodes()
        .filter(|node| is_media_node(&node.kind))
        .map(|node| node.id)
        .collect();
    for (_, command) in undo.undo.iter().chain(&undo.redo) {
        record_media_nodes(command, &mut ids);
    }
    for (_, command) in undo.undo.iter_mut().chain(&mut undo.redo) {
        rebase_command(command, &ids, old, new);
    }
}

fn write_script(
    dag: &mut Dag,
    undo: &mut UndoStack,
    path: &Path,
    directories: Option<(&Path, &Path)>,
) -> std::io::Result<Vec<(NodeId, String)>> {
    let edits: Vec<_> = directories.map_or_else(Vec::new, |(old, new)| {
        dag.nodes()
            .filter(|node| is_media_node(&node.kind))
            .filter_map(|node| {
                let prior = node.knobs.get("file")?;
                let KnobValue::Text(rebased) = rebase_file_value(prior, old, new)? else {
                    return None;
                };
                Some((node.id, prior.clone(), rebased))
            })
            .collect()
    });
    for (id, _, rebased) in &edits {
        if let Some(node) = dag.node_mut(*id) {
            node.knobs.insert("file", KnobValue::Text(rebased.clone()));
        }
    }
    if let Err(error) = atomic_write_string(path, &dag.export_to_tcl()) {
        for (id, previous, _) in edits {
            if let Some(node) = dag.node_mut(id) {
                node.knobs.insert("file", previous);
            }
        }
        return Err(error);
    }
    if let Some((old, new)) = directories.filter(|(old, new)| old != new) {
        rebase_save_history(undo, dag, old, new);
    }
    Ok(edits
        .into_iter()
        .map(|(node, _, value)| {
            dag.invalidate_downstream(node);
            (node, value)
        })
        .collect())
}

fn set_project_dir(
    dir: Option<PathBuf>,
    ctx: &mut EvalContext,
    dag: &mut Dag,
    epoch: &RenderEpoch,
    events: &Sender<KernelEvent>,
    render_dirty: &mut bool,
) {
    if dir.as_deref() == ctx.project_dir() {
        return;
    }
    if let Some(dir) = dir {
        ctx.insert(ProjectDir(dir));
    } else {
        ctx.remove::<ProjectDir>();
    }
    dag.clear_cache();
    let _ = events.send(KernelEvent::EpochChanged(epoch.bump()));
    *render_dirty = true;
}

/// Context bundle for [`apply_kernel_message`], keeping the argument count
/// under clippy's limit while giving the helper access to all live state.
/// Applies a single kernel message to the live DAG/undo state, mirroring the
/// message handling in [`kernel_loop`]. Used both for the initial drain and
/// for the anti-starvation preemption retry drain so both paths apply
/// identical logic without duplication.
///
/// Returns control through `render_dirty` and `shutdown` out-params.
#[allow(clippy::too_many_arguments)]
fn apply_kernel_message(
    dag: &mut Dag,
    undo: &mut UndoStack,
    events: &Sender<KernelEvent>,
    viewer_node: &mut Option<NodeId>,
    _displayed_target: &mut Option<NodeId>,
    base_ctx: &mut EvalContext,
    epoch: &RenderEpoch,
    governor: &MemoryGovernor,
    frames: &Sender<FrameNotification>,
    render_dirty: &mut bool,
    graph_revision: &mut u64,
    shutdown: &mut bool,
    active_write: &mut Option<ActiveWriteJob>,
    active_track: &mut Option<ActiveTrackJob>,
    playback: &mut PlaybackRamCache,
    write_cancel: &WriteCancellation,
    track_cancel: &WriteCancellation,
    message: KernelMessage,
) {
    if matches!(
        message,
        KernelMessage::CancelWriteRender
            | KernelMessage::Shutdown
            | KernelMessage::Execute(_)
            | KernelMessage::PreviewKnobCurve { .. }
            | KernelMessage::PreviewKnob { .. }
            | KernelMessage::Undo
            | KernelMessage::Redo
            | KernelMessage::NewScript
            | KernelMessage::ReplaceDag { .. }
            | KernelMessage::RouteNukeViewer { .. }
            | KernelMessage::SetBaseContext(_)
            | KernelMessage::SetProjectSettings { .. }
    ) && let Some(job) = active_write.take()
    {
        job.finish(WriteOutcome::Cancelled, dag, events, governor);
        *render_dirty = true;
    }

    if matches!(message, KernelMessage::CancelTrack) {
        if let Some(job) = active_track.take() {
            let (needs_render, committed) =
                job.finish(TrackOutcome::Cancelled, dag, undo, events, governor);
            if needs_render {
                *render_dirty = true;
            }
            if committed {
                *graph_revision = graph_revision.wrapping_add(1);
                // Invalidate the playback cache so the Viewer cannot reuse
                // packets rendered with the prior transform, mirroring the
                // normal tracking-finish invalidation.
                playback.invalidate(events);
                let mut frame = FrameNotification::cleared(None, epoch.current());
                frame.graph_revision = *graph_revision;
                let _ = frames.send(frame);
            }
        }
        return;
    }
    if should_abort_tracking(&message)
        && let Some(job) = active_track.take()
    {
        job.abort(events);
        dag.clear_cache();
        *render_dirty = true;
    }

    let request = match message {
        KernelMessage::ExecuteWriteNode { node } => {
            let frame_knob = |name| match dag.node(node).and_then(|node| node.knobs.get(name)) {
                Some(KnobValue::Int(value)) => *value,
                _ => 1,
            };
            Some(WriteRequest {
                node,
                first: frame_knob("first"),
                last: frame_knob("last"),
                step: 1,
                proxy_scale: 1.0,
                skip_existing: false,
                legacy: true,
            })
        }
        KernelMessage::StartWriteRender {
            node,
            first,
            last,
            step,
            proxy_scale,
            skip_existing,
        } => Some(WriteRequest {
            node,
            first,
            last,
            step,
            proxy_scale,
            skip_existing,
            legacy: false,
        }),
        _ => None,
    };
    if let Some(request) = request {
        if active_write.is_some() {
            let _ = events.send(KernelEvent::ScriptError {
                message: "A render is already in progress".into(),
            });
        } else {
            write_cancel.reset_for_start();
            match ActiveWriteJob::start(
                request,
                dag,
                base_ctx,
                Arc::clone(&write_cancel.flag),
                events,
            ) {
                Ok(job) => *active_write = Some(job),
                Err(message) => {
                    let _ = events.send(KernelEvent::ScriptError { message });
                }
            }
        }
        return;
    }

    if let KernelMessage::StartTrack {
        node,
        direction,
        start_frame,
        end_frame,
        proxy_scale,
    } = message
    {
        if active_track.is_some() {
            let _ = events.send(KernelEvent::TrackFailed {
                node,
                frame: start_frame,
                frames_tracked: 0,
                message: "A tracking job is already in progress".into(),
            });
        } else {
            track_cancel.reset_for_start();
            let request = TrackJobRequest {
                node,
                direction,
                start_frame,
                end_frame,
                proxy_scale,
            };
            match ActiveTrackJob::start(request, dag, base_ctx, events) {
                Ok(job) => *active_track = Some(job),
                Err(message) => {
                    let _ = events.send(KernelEvent::TrackFailed {
                        node,
                        frame: start_frame,
                        frames_tracked: 0,
                        message,
                    });
                }
            }
        }
        return;
    }

    match message {
        KernelMessage::PreviewKnobCurve { node, name, curves } => {
            if dag
                .apply_command(UndoableCommand::SetKnobCurve {
                    node,
                    name,
                    curves,
                    previous: Vec::new(),
                })
                .is_ok()
            {
                let _ = events.send(KernelEvent::EpochChanged(epoch.bump()));
                *render_dirty = true;
                *graph_revision = graph_revision.wrapping_add(1);
            }
        }
        KernelMessage::PreviewKnob { node, knob, value } => {
            if dag.set_knob(node, knob, value).is_ok() {
                dag.invalidate_downstream(node);
                let _ = events.send(KernelEvent::EpochChanged(epoch.bump()));
                *render_dirty = true;
                *graph_revision = graph_revision.wrapping_add(1);
            }
        }
        KernelMessage::Execute(command) => {
            let is_pixel_changing = !command.is_layout_only();
            if apply_and_record(dag, undo, events, command) == Some(true) {
                *render_dirty = true;
                if is_pixel_changing {
                    *graph_revision = graph_revision.wrapping_add(1);
                }
            }
        }
        KernelMessage::Undo => {
            if let Some(command) = undo.undo() {
                match dag.undo_command(&command) {
                    Ok(()) => {
                        dag.clear_cache();
                        *render_dirty = true;
                        if !command.is_layout_only() {
                            *graph_revision = graph_revision.wrapping_add(1);
                        }
                        let _ = events.send(KernelEvent::Undone(command));
                        let _ = events.send(KernelEvent::DirtyStateChanged {
                            is_dirty: undo.is_dirty(),
                        });
                    }
                    Err(error) => {
                        let _ = events.send(KernelEvent::CommandFailed {
                            command,
                            message: error.to_string(),
                        });
                    }
                }
            }
        }
        KernelMessage::Redo => {
            if let Some(command) = undo.redo() {
                match dag.apply_command(command.clone()) {
                    Ok(_) => {
                        dag.clear_cache();
                        *render_dirty = true;
                        if !command.is_layout_only() {
                            *graph_revision = graph_revision.wrapping_add(1);
                        }
                        let _ = events.send(KernelEvent::Redone(command));
                        let _ = events.send(KernelEvent::DirtyStateChanged {
                            is_dirty: undo.is_dirty(),
                        });
                    }
                    Err(error) => {
                        let _ = events.send(KernelEvent::CommandFailed {
                            command,
                            message: error.to_string(),
                        });
                    }
                }
            }
        }
        KernelMessage::BumpEpoch => {
            let _ = events.send(KernelEvent::EpochChanged(epoch.bump()));
        }
        KernelMessage::SetViewportRoi(roi) => {
            if base_ctx.viewport_roi() != roi {
                if let Some(roi) = roi {
                    base_ctx.insert(roi);
                } else {
                    base_ctx.remove::<ViewportRoi>();
                }
                let _ = events.send(KernelEvent::EpochChanged(epoch.bump()));
                *render_dirty = true;
            }
        }
        KernelMessage::SetProjectDir(dir) => {
            set_project_dir(dir, base_ctx, dag, epoch, events, render_dirty);
        }
        KernelMessage::SetBaseContext(context) => {
            dag.set_project_format(context.project_format());
            *base_ctx = context;
            *render_dirty = true;
        }
        KernelMessage::SetProjectSettings {
            settings,
            mark_dirty,
        } => {
            dag.set_project_settings(settings);
            if let Some(settings) = settings {
                base_ctx.insert(settings.format());
            }
            dag.clear_cache();
            let _ = events.send(KernelEvent::EpochChanged(epoch.bump()));
            *render_dirty = true;
            *graph_revision = graph_revision.wrapping_add(1);
            if mark_dirty {
                undo.project_settings_dirty = true;
                let _ = events.send(KernelEvent::DirtyStateChanged { is_dirty: true });
            }
        }
        KernelMessage::SetWipeNode(_)
        | KernelMessage::SetSecondaryViewerNode(_)
        | KernelMessage::SetSecondaryViewerRoi(_)
        | KernelMessage::SetSecondaryViewerProxy(_) => {}
        KernelMessage::SetViewerNode(node) => {
            base_ctx.remove::<ViewportRoi>();
            *viewer_node = node;
            let _ = events.send(KernelEvent::ViewerChanged(node));
            *render_dirty = true;
        }
        KernelMessage::RouteNukeViewer {
            target_node,
            fallback_pos,
        } => {
            *render_dirty |= base_ctx.remove::<ViewportRoi>().is_some();
            if let Some(viewer) = route_nuke_viewer(dag, undo, events, target_node, fallback_pos) {
                *viewer_node = Some(viewer);
                let _ = events.send(KernelEvent::ViewerChanged(Some(viewer)));
                let _ = events.send(KernelEvent::EpochChanged(epoch.bump()));
                let _ = events.send(KernelEvent::DirtyStateChanged {
                    is_dirty: undo.is_dirty(),
                });
                *render_dirty = true;
                *graph_revision = graph_revision.wrapping_add(1);
            }
        }
        KernelMessage::RequestRender => {
            *render_dirty = true;
        }
        KernelMessage::TriggerRender => {
            dag.cache_mut().clear();
            *render_dirty = true;
            *graph_revision = graph_revision.wrapping_add(1);
        }
        KernelMessage::ReloadNode { node } => {
            dag.invalidate_downstream(node);
            // The downstream helper excludes the source itself. Remove its
            // cached output at every frame without touching upstream packets.
            dag.cache_mut().retain(|_, entry| entry.node_id != node);
            let _ = events.send(KernelEvent::EpochChanged(epoch.bump()));
            *render_dirty = true;
            *graph_revision = graph_revision.wrapping_add(1);
        }
        KernelMessage::SetTime(frame) => {
            base_ctx.insert(Time(frame));
            let _ = events.send(KernelEvent::EpochChanged(epoch.bump()));
            *render_dirty = true;
        }
        KernelMessage::SetProxyScale(scale) => {
            base_ctx.remove::<ViewportRoi>();
            base_ctx.insert(ProxyScale(ProxyScale::sanitized(scale)));
            let _ = events.send(KernelEvent::EpochChanged(epoch.bump()));
            *render_dirty = true;
        }
        KernelMessage::MarkClean => {
            undo.clear_and_mark_clean();
            let _ = events.send(KernelEvent::DirtyStateChanged { is_dirty: false });
        }
        KernelMessage::NewScript => {
            base_ctx.remove::<ProjectDir>();
            base_ctx.remove::<ViewportRoi>();
            *dag = Dag::new();
            undo.clear_and_mark_clean();
            *viewer_node = None;
            let _ = events.send(KernelEvent::EpochChanged(epoch.bump()));
            let _ = events.send(KernelEvent::DirtyStateChanged { is_dirty: false });
            let _ = frames.send(
                FrameNotification::cleared(None, epoch.current())
                    .with_graph_revision(*graph_revision),
            );
            let _ = events.send(KernelEvent::MemoryStats {
                allocated_bytes: governor.allocated_bytes(),
                max_bytes: governor.max_bytes(),
            });
            *render_dirty = true;
            *graph_revision = graph_revision.wrapping_add(1);
        }
        KernelMessage::ReplaceDag {
            dag: new_dag,
            viewer_target,
        } => {
            base_ctx.remove::<ViewportRoi>();
            *dag = *new_dag;
            if let Some(format) = dag.project_format() {
                base_ctx.insert(format);
            }
            dag.clear_cache();
            undo.clear_and_mark_clean();
            *viewer_node = viewer_target;
            let _ = events.send(KernelEvent::EpochChanged(epoch.bump()));
            let _ = events.send(KernelEvent::DirtyStateChanged { is_dirty: false });
            let _ = events.send(KernelEvent::MemoryStats {
                allocated_bytes: governor.allocated_bytes(),
                max_bytes: governor.max_bytes(),
            });
            *render_dirty = true;
            *graph_revision = graph_revision.wrapping_add(1);
        }
        KernelMessage::SaveScript { path } => {
            let dir = std::path::absolute(&path)
                .ok()
                .and_then(|path| path.parent().map(Path::to_path_buf));
            let directories = base_ctx.project_dir().zip(dir.as_deref());
            match write_script(dag, undo, &path, directories) {
                Ok(rebased) => {
                    set_project_dir(dir, base_ctx, dag, epoch, events, render_dirty);
                    if !rebased.is_empty() {
                        let _ = events.send(KernelEvent::MediaPathsRebased(rebased));
                    }
                    undo.mark_saved();
                    let _ = events.send(KernelEvent::ScriptSaved { path: path.clone() });
                    let _ = events.send(KernelEvent::DirtyStateChanged { is_dirty: false });
                }
                Err(e) => {
                    // A failed save must leave the graph dirty so the user is
                    // never told an unwritten file is safe. Re-broadcast the
                    // authoritative dirty state alongside the error.
                    let _ = events.send(KernelEvent::ScriptError {
                        message: e.to_string(),
                    });
                    let _ = events.send(KernelEvent::DirtyStateChanged {
                        is_dirty: undo.is_dirty(),
                    });
                }
            }
        }
        KernelMessage::WriteAutoSave {
            path,
            source_path,
            generation,
        } => {
            // A background snapshot is not a user save: never touch the undo
            // stack, the dirty flag, or the viewer. Derive the final filename
            // from the exact serialized DAG so a queued schema-2 edit can never
            // land inside a schema-1 `autosave.tnv` slot.
            let tcl = dag.export_to_tcl();
            let path = authoritative_autosave_path(path, &tcl);
            let snapshot = tcl_with_recovery_metadata(&tcl, source_path.as_deref());
            let error = atomic_write_string(&path, &snapshot)
                .err()
                .map(|error| sanitize_error_message(&error.to_string()));
            let _ = events.send(KernelEvent::AutoSaveFinished {
                path,
                generation,
                ok: error.is_none(),
                error,
            });
        }
        KernelMessage::ExecuteWriteNode { .. }
        | KernelMessage::StartWriteRender { .. }
        | KernelMessage::CancelWriteRender
        | KernelMessage::StartTrack { .. }
        | KernelMessage::CancelTrack => {}
        KernelMessage::Shutdown => {
            *shutdown = true;
        }
        KernelMessage::PurgeCache => {
            // Drop all cached DAG packets, releasing their MemoryPermits.
            dag.clear_cache();
            // Invoke the injected external cache purger (e.g. DiskCache::clear)
            // if one was registered in the base context.
            if let Some(purger) = base_ctx.get::<ExternalCachePurger>() {
                (purger.0)();
            }
            let _ = events.send(KernelEvent::MemoryStats {
                allocated_bytes: governor.allocated_bytes(),
                max_bytes: governor.max_bytes(),
            });
        }
    }
}

/// What one [`render_viewer`] attempt produced.
enum RenderOutcome {
    /// A frame (possibly a deliberate clear) for the UI.
    Frame(FrameNotification),
    /// Nothing to send; the displayed image is already correct.
    Unchanged,
    /// A newer render epoch arrived mid-render; retry with the newest state.
    Preempted,
}

#[cfg(test)]
impl RenderOutcome {
    /// Consumes the outcome, panicking unless a frame was produced.
    fn expect_frame(self, message: &str) -> FrameNotification {
        match self {
            Self::Frame(notification) => notification,
            Self::Unchanged => panic!("{message}: no frame (nothing changed)"),
            Self::Preempted => panic!("{message}: the render was preempted"),
        }
    }

    /// `true` when this attempt produced no frame for the UI.
    fn is_none(&self) -> bool {
        !matches!(self, Self::Frame(_))
    }
}

/// Makes a node error message safe to paint in the UI: one line of printable
/// ASCII. Control characters become spaces and non-ASCII characters become `?`
/// so the canvas tooltip and Viewer banner can never split a UTF-8 boundary.
fn sanitize_error_message(message: &str) -> String {
    message
        .chars()
        .map(|c| {
            if c.is_ascii_graphic() || c == ' ' {
                c
            } else if c == '\n' || c == '\r' || c == '\t' {
                ' '
            } else {
                '?'
            }
        })
        .collect()
}

/// Evaluates the viewer and yields the notification the UI should receive.
///
/// Every dead end clears the viewer instead of leaving stale pixels behind:
/// a deleted target, a panic, a missing input, or a chain that produced no
/// payload all send an empty [`FrameNotification`]. `displayed_target` tracks
/// what the UI is currently showing so an unbound viewer only emits a cleared
/// frame when there is actually something to clear.
fn render_viewer(
    dag: &mut Dag,
    viewer_node: &mut Option<NodeId>,
    displayed_target: &mut Option<NodeId>,
    context: &EvalContext,
    governor: &MemoryGovernor,
    epoch: &RenderEpoch,
    events: &Sender<KernelEvent>,
) -> RenderOutcome {
    let Some(target) = *viewer_node else {
        // Nothing is bound: clear only if the UI is still showing something.
        return displayed_target
            .take()
            .map(|_| RenderOutcome::Frame(FrameNotification::cleared(None, epoch.bump())))
            .unwrap_or(RenderOutcome::Unchanged);
    };

    if !dag.contains_node(target) {
        *viewer_node = None;
        *displayed_target = None;
        let _ = events.send(KernelEvent::ViewerChanged(None));
        return RenderOutcome::Frame(FrameNotification::cleared(None, epoch.bump()));
    }

    let current_epoch = epoch.bump();
    let mut viewer_context = context.clone();
    viewer_context.insert(ClipOutputToFormat);
    match dag.evaluate_pull_with_origin(target, &viewer_context, governor, epoch, current_epoch) {
        Ok(packet) if !packet.is_empty() => {
            *displayed_target = Some(target);
            let _ = events.send(KernelEvent::PerfSnapshot(dag.take_perf_samples()));
            // A clean render clears any stale error badge.
            let _ = events.send(KernelEvent::NodeErrors(Vec::new()));
            let mut frame = FrameNotification::frame(target, current_epoch, packet)
                .with_viewport_roi(context.viewport_roi());
            frame.proxy_scale = context.proxy_scale();
            RenderOutcome::Frame(frame)
        }
        Ok(_packet) => {
            // The chain exists but produced nothing displayable: an
            // unconnected `Viewer`, a detached upstream wire, or a
            // metadata-only packet.
            *displayed_target = None;
            let _ = events.send(KernelEvent::PerfSnapshot(dag.take_perf_samples()));
            let _ = events.send(KernelEvent::NodeErrors(Vec::new()));
            RenderOutcome::Frame(FrameNotification::cleared(Some(target), current_epoch))
        }
        // Preemption is not a failure: the artist moved the timeline or a knob
        // while this render ran. Keep the last good image on screen and let
        // the caller retry with the newest state -- clearing here would blank
        // the viewer on every mid-drag preemption.
        Err((_, NodeError::Preempted)) => {
            // A mid-drag preemption can happen many times per second; drain the
            // partial samples so the buffer cannot grow without bound. The
            // mirror merges them, so no earlier bar is lost.
            let _ = events.send(KernelEvent::PerfSnapshot(dag.take_perf_samples()));
            let _ = events.send(KernelEvent::NodeErrors(Vec::new()));
            RenderOutcome::Preempted
        }
        Err((origin, NodeError::Panic(message))) => {
            *displayed_target = None;
            let _ = events.send(KernelEvent::NodeCrashed {
                node: origin,
                message: message.clone(),
            });
            // Keep the timings of every node that did evaluate before the
            // crash so the canvas still shows honest bars.
            let _ = events.send(KernelEvent::PerfSnapshot(dag.take_perf_samples()));
            let _ = events.send(KernelEvent::NodeErrors(vec![NodeErrorInfo {
                node: origin,
                message: sanitize_error_message(&message),
                crashed: true,
            }]));
            RenderOutcome::Frame(FrameNotification::cleared(Some(target), current_epoch))
        }
        Err((origin, error)) => {
            // Missing inputs and memory pressure are normal during interactive
            // editing. Clear the image; the next change retries. Emit the
            // partial timings so startup bars appear even when the very first
            // render cannot complete. Report the exact failing origin node,
            // not the viewer target.
            *displayed_target = None;
            let _ = events.send(KernelEvent::PerfSnapshot(dag.take_perf_samples()));
            let _ = events.send(KernelEvent::NodeErrors(vec![NodeErrorInfo {
                node: origin,
                message: sanitize_error_message(&error.to_string()),
                crashed: false,
            }]));
            RenderOutcome::Frame(FrameNotification::cleared(Some(target), current_epoch))
        }
    }
}

/// Applies a command, records it for undo, and returns whether it needs a render.
/// `None` means the command failed.
///
/// Destructive commands are enriched from the live DAG first, so the undo stack
/// always holds a full snapshot even if the UI's mirror was stale.
fn apply_and_record(
    dag: &mut Dag,
    undo: &mut UndoStack,
    events: &Sender<KernelEvent>,
    command: UndoableCommand,
) -> Option<bool> {
    if let UndoableCommand::ConnectEdge {
        from_node,
        from_port,
        to_node,
        to_port,
    } = &command
        && dag.edges().any(|edge| {
            edge.from_node == *from_node
                && edge.from_port == *from_port
                && edge.to_node == *to_node
                && edge.to_port == *to_port
        })
    {
        return Some(false);
    }
    let command = dag.enrich(command);
    let command_for_error = command.clone();
    // The DAG's legacy SetKnobCurve implementation also invalidates internally.
    // Only batches containing a curve can lose entries during rollback; keep
    // a shallow snapshot for those, not for normal knob edits or wire splices.
    let rollback_cache = (matches!(command, UndoableCommand::Batch(_))
        && command.contains_curve_edit())
    .then(|| dag.cache().clone());
    match dag.apply_command(command) {
        Ok(enriched_command) => {
            invalidate_cache_for_command(dag, &enriched_command);
            let needs_render = !enriched_command.is_layout_only();
            undo.push(enriched_command.clone());
            let _ = events.send(KernelEvent::Applied(enriched_command));
            // Every graph edit mutates the undo stack, so the dirty flag must
            // be reported to the UI.
            let _ = events.send(KernelEvent::DirtyStateChanged {
                is_dirty: undo.is_dirty(),
            });
            Some(needs_render)
        }
        Err(error) => {
            if let Some(cache) = rollback_cache {
                *dag.cache_mut() = cache;
            }
            let _ = events.send(KernelEvent::CommandFailed {
                command: command_for_error,
                message: error.to_string(),
            });
            None
        }
    }
}

/// Invalidates a successfully applied command against the final graph.
fn invalidate_cache_for_command(dag: &mut Dag, command: &UndoableCommand) {
    match command {
        UndoableCommand::MoveNode { .. } | UndoableCommand::AddNode { .. } => {}
        UndoableCommand::SetKnob { node, .. }
        | UndoableCommand::SetKnobCurve { node, .. }
        | UndoableCommand::SetKnobExpression { node, .. }
        | UndoableCommand::SetCloneSource { node, .. }
        | UndoableCommand::SetDisabled { node, .. }
        | UndoableCommand::SetGroupMetadata { id: node, .. }
        | UndoableCommand::GroupMetadataChanged { id: node, .. }
        | UndoableCommand::ConnectEdge { to_node: node, .. }
        | UndoableCommand::DisconnectEdge { to_node: node, .. } => dag.invalidate_downstream(*node),
        UndoableCommand::Batch(commands) => {
            for command in commands {
                invalidate_cache_for_command(dag, command);
            }
        }
        UndoableCommand::RemoveNode { .. } | UndoableCommand::RestoreNode { .. } => {
            dag.clear_cache()
        }
    }
}

/// Atomically routes a physical `Viewer` node at `target_node`.
///
/// Collects all DAG mutations (optional `AddNode("Viewer")`, optional
/// `DisconnectEdge` on `PortId(0)`, and `ConnectEdge` on `PortId(0)`) and
/// executes them through [`UndoStack`] as a single [`UndoableCommand::Batch`]
/// so pressing `Ctrl+Z` undoes the entire viewer routing operation in one step.
///
/// Returns the viewer id when the route succeeded.
fn route_nuke_viewer(
    dag: &mut Dag,
    undo: &mut UndoStack,
    events: &Sender<KernelEvent>,
    target_node: NodeId,
    fallback_pos: (f32, f32),
) -> Option<NodeId> {
    if dag
        .node(target_node)
        .is_none_or(|node| node.kind == "StickyNote")
    {
        return None;
    }

    // Routing a Viewer node at itself just binds it.
    if dag
        .node(target_node)
        .is_some_and(|node| node.kind == "Viewer")
    {
        return Some(target_node);
    }

    let existing_viewer = dag
        .nodes()
        .find(|node| node.kind == "Viewer")
        .map(|node| node.id);

    // Build all mutations up front so they can be applied atomically.
    let mut cmds: Vec<UndoableCommand> = Vec::new();

    let viewer_id = match existing_viewer {
        Some(id) => id,
        None => {
            let id = dag.next_node_id();
            cmds.push(UndoableCommand::AddNode {
                id,
                kind: "Viewer".to_string(),
                x: fallback_pos.0,
                y: fallback_pos.1,
            });
            id
        }
    };

    // Port 0 is the single input a Viewer accepts; replace whatever was there.
    let current_input = dag
        .edges()
        .find(|edge| edge.to_node == viewer_id && edge.to_port == PortId(0))
        .copied();
    if let Some(edge) = current_input {
        if edge.from_node == target_node && edge.from_port == PortId(0) {
            return Some(viewer_id);
        }
        cmds.push(UndoableCommand::DisconnectEdge {
            from_node: edge.from_node,
            from_port: edge.from_port,
            to_node: edge.to_node,
            to_port: edge.to_port,
        });
    }

    cmds.push(UndoableCommand::ConnectEdge {
        from_node: target_node,
        from_port: PortId(0),
        to_node: viewer_id,
        to_port: PortId(0),
    });

    let batch = UndoableCommand::from_vec(cmds)?;
    apply_and_record(dag, undo, events, batch).map(|_| viewer_id)
}

#[cfg(test)]
mod tests {
    #[test]
    fn playback_cache_enforces_byte_budget_with_lru_eviction() {
        let mut cache = PlaybackRamCache::with_limits(128, 300);
        let key = |frame| (NodeId(1), frame, 0, None);
        let packet = || Arc::new(Packet::new().with_estimated_bytes(100));
        for frame in 1..=3 {
            cache.insert(key(frame), packet());
        }
        assert!(cache.get(key(1)).is_some());
        cache.insert(key(4), packet());
        assert!(!cache.packets.contains_key(&key(2)));
        for frame in [1, 3, 4] {
            assert!(cache.packets.contains_key(&key(frame)));
        }
        assert_eq!(cache.cached_bytes, 300);
    }

    #[test]
    fn playback_cache_skips_single_frame_larger_than_byte_budget_and_tracks_overwrites() {
        let mut cache = PlaybackRamCache::with_limits(128, 300);
        let key = |frame| (NodeId(1), frame, 0, None);
        let packet = |bytes| Arc::new(Packet::new().with_estimated_bytes(bytes));
        cache.insert(key(1), packet(100));
        cache.insert(key(2), packet(100));
        cache.insert(key(3), packet(500));
        cache.insert(key(1), packet(500));
        assert_eq!(cache.packets.len(), 2);
        assert_eq!(cache.cached_bytes, 200);
        cache.insert(key(1), packet(200));
        assert_eq!(cache.cached_bytes, 300);
        cache.insert(key(1), packet(25));
        assert_eq!(cache.cached_bytes, 125);
        let (events, received) = unbounded();
        cache.invalidate(&events);
        assert!(cache.packets.is_empty());
        assert_eq!(cache.cached_bytes, 0);
        assert_eq!(
            received.try_recv(),
            Ok(KernelEvent::PlaybackCacheUpdated(Vec::new()))
        );
    }

    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use crate::dag::Edge;
    use crate::knobs::{KnobTable, KnobValue};
    use crate::registry::NodeCartridgeDescriptor;
    use crate::types::{AnimationCurve, InterpMode, Keyframe};

    #[test]
    fn atomic_write_string_replaces_existing_file_without_leaving_temp() {
        let dir = std::env::temp_dir().join(format!("tanova-atomic-write-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create fixture directory");
        let path = dir.join("project.tnv");
        atomic_write_string(&path, "initial contents").expect("initial save");
        atomic_write_string(&path, "updated").expect("replace existing save");
        assert_eq!(
            std::fs::read_to_string(&path).expect("read save"),
            "updated"
        );
        assert_eq!(std::fs::read_dir(&dir).expect("list directory").count(), 1);
        std::fs::remove_dir_all(dir).expect("remove fixture directory");
    }

    struct ConstantProbe;

    impl crate::types::NodeTrait for ConstantProbe {
        fn evaluate(&self, _ctx: &EvalContext, _inputs: &[Packet]) -> Result<Packet, NodeError> {
            let mut packet = Packet::new();
            packet.insert(7u32);
            Ok(packet)
        }

        fn serialize_to_tcl(&self) -> String {
            "Constant {}".to_string()
        }
    }

    fn constant_knobs() -> KnobTable {
        KnobTable::new()
    }

    fn constant_factory() -> Arc<dyn crate::types::NodeTrait> {
        Arc::new(ConstantProbe)
    }

    inventory::submit! {
        NodeCartridgeDescriptor {
            kind: "Constant",
            default_knobs: constant_knobs,
            factory: constant_factory,
        }
    }

    struct TimeProbe;

    impl crate::types::NodeTrait for TimeProbe {
        fn evaluate(&self, ctx: &EvalContext, _inputs: &[Packet]) -> Result<Packet, NodeError> {
            let mut packet = Packet::new();
            packet.insert(Time(ctx.time().unwrap_or(-1.0)));
            Ok(packet)
        }

        fn serialize_to_tcl(&self) -> String {
            "TimeProbe {}".to_string()
        }
    }

    fn time_probe_knobs() -> KnobTable {
        KnobTable::new()
    }

    fn time_probe_factory() -> Arc<dyn crate::types::NodeTrait> {
        Arc::new(TimeProbe)
    }

    static EXTERNAL_EVALS: AtomicUsize = AtomicUsize::new(0);

    struct ExternalProbe;

    impl crate::types::NodeTrait for ExternalProbe {
        fn evaluate(&self, _ctx: &EvalContext, _inputs: &[Packet]) -> Result<Packet, NodeError> {
            let value = EXTERNAL_EVALS.fetch_add(1, Ordering::SeqCst);
            let mut packet = Packet::new();
            packet.insert(value as u32);
            Ok(packet)
        }

        fn serialize_to_tcl(&self) -> String {
            "ExternalProbe {}".to_string()
        }
    }

    fn external_probe_factory() -> Arc<dyn crate::types::NodeTrait> {
        Arc::new(ExternalProbe)
    }

    inventory::submit! {
        NodeCartridgeDescriptor {
            kind: "ExternalProbe",
            default_knobs: time_probe_knobs,
            factory: external_probe_factory,
        }
    }

    /// A cartridge that reserves a fixed number of bytes from the governor so
    // its cached packet holds a `MemoryPermit` until the cache is purged.
    struct PermitPurgerNode;

    impl crate::types::NodeTrait for PermitPurgerNode {
        fn evaluate(&self, ctx: &EvalContext, _inputs: &[Packet]) -> Result<Packet, NodeError> {
            let governor = ctx
                .governor()
                .ok_or_else(|| NodeError::Other("governor was not injected".to_string()))?;
            let _permit = governor.request_permit(1024)?;
            let mut packet = Packet::new();
            packet.insert(42u32);
            Ok(packet)
        }

        fn serialize_to_tcl(&self) -> String {
            "PermitPurgerNode {}".to_string()
        }
    }

    fn permit_purger_factory() -> Arc<dyn crate::types::NodeTrait> {
        Arc::new(PermitPurgerNode)
    }

    inventory::submit! {
        NodeCartridgeDescriptor {
            kind: "PermitPurger",
            default_knobs: constant_knobs,
            factory: permit_purger_factory,
        }
    }

    fn next_event(kernel: &KernelHandle) -> KernelEvent {
        loop {
            let event = kernel
                .events()
                .recv_timeout(Duration::from_secs(5))
                .expect("kernel thread should emit an event");
            // Skip infrastructure events emitted as side effects of commands;
            // callers interested in those can inspect them separately.
            match &event {
                KernelEvent::DirtyStateChanged { .. }
                | KernelEvent::ScriptSaved { .. }
                | KernelEvent::ScriptError { .. }
                | KernelEvent::MemoryStats { .. }
                | KernelEvent::PerfSnapshot(_)
                | KernelEvent::NodeErrors(_)
                | KernelEvent::PlaybackCacheUpdated(_) => continue,
                _ => return event,
            }
        }
    }

    inventory::submit! {
        NodeCartridgeDescriptor {
            kind: "TimeProbe",
            default_knobs: time_probe_knobs,
            factory: time_probe_factory,
        }
    }

    #[test]
    fn coalesce_proxy_selection_keeps_the_latest_scale_without_crossing_other_messages() {
        let messages = coalesce_batch(vec![
            KernelMessage::SetProxyScale(0.5),
            KernelMessage::SetProxyScale(0.25),
            KernelMessage::RequestRender,
            KernelMessage::SetProxyScale(1.0),
        ]);
        assert!(matches!(
            messages.as_slice(),
            [
                KernelMessage::SetProxyScale(0.25),
                KernelMessage::RequestRender,
                KernelMessage::SetProxyScale(1.0),
            ]
        ));
    }

    #[test]
    fn write_spawn_batch_preserves_upstream_cache_and_move_node_skips_render() {
        struct CountedSource(Arc<AtomicUsize>);
        impl crate::NodeTrait for CountedSource {
            fn evaluate(&self, _: &EvalContext, _: &[Packet]) -> Result<Packet, NodeError> {
                self.0.fetch_add(1, Ordering::Relaxed);
                let mut packet = Packet::new();
                packet.insert(21_u32);
                Ok(packet)
            }

            fn serialize_to_tcl(&self) -> String {
                "CountedSource {}".into()
            }
        }

        let source = NodeId(1);
        let write = NodeId(2);
        let viewer = NodeId(3);
        let evaluations = Arc::new(AtomicUsize::new(0));
        let mut dag = Dag::new();
        dag.add_node_with_implementation(
            source,
            "CountedSource",
            Arc::new(CountedSource(evaluations.clone())),
        )
        .unwrap();
        dag.add_node(viewer, "Viewer").unwrap();
        let kernel = KernelHandle::spawn().unwrap();
        kernel
            .send(KernelMessage::ReplaceDag {
                dag: Box::new(dag),
                viewer_target: Some(source),
            })
            .unwrap();
        let receive_frame = || {
            kernel
                .frames()
                .recv_timeout(Duration::from_secs(5))
                .unwrap()
        };
        let warm = receive_frame();
        let move_viewer = |from_x, to_x| UndoableCommand::MoveNode {
            id: viewer,
            from_x,
            to_x,
            from_y: 0.0,
            to_y: 0.0,
        };
        let connect = |from_node, to_node| UndoableCommand::ConnectEdge {
            from_node,
            from_port: PortId(0),
            to_node,
            to_port: PortId(0),
        };
        let spawn = UndoableCommand::Batch(vec![
            UndoableCommand::AddNode {
                id: write,
                kind: "Write".into(),
                x: 0.0,
                y: 0.0,
            },
            connect(source, write),
            connect(write, viewer),
            move_viewer(0.0, 20.0),
        ]);
        kernel.send(KernelMessage::Execute(spawn)).unwrap();
        let after_spawn = receive_frame();
        assert!(
            Arc::ptr_eq(&warm.packet, &after_spawn.packet),
            "the upstream cache entry must survive"
        );
        assert_eq!(evaluations.load(Ordering::Relaxed), 1);

        kernel
            .send(KernelMessage::SetViewerNode(Some(viewer)))
            .unwrap();
        let rendered = receive_frame();
        assert_eq!(rendered.packet.get::<u32>(), Some(&21));
        assert_eq!(evaluations.load(Ordering::Relaxed), 1);
        let epoch = kernel.render_epoch().current();
        let applied = || loop {
            if let KernelEvent::Applied(command) = next_event(&kernel) {
                return command;
            }
        };
        assert!(matches!(applied(), UndoableCommand::Batch(ref cmds) if cmds.len() == 4));
        for command in [
            move_viewer(20.0, 30.0),
            UndoableCommand::Batch(vec![move_viewer(30.0, 40.0), move_viewer(40.0, 50.0)]),
        ] {
            kernel
                .send(KernelMessage::Execute(command.clone()))
                .unwrap();
            assert_eq!(applied(), command);
            assert!(
                matches!(
                    kernel.frames().recv_timeout(Duration::from_millis(80)),
                    Err(crossbeam_channel::RecvTimeoutError::Timeout)
                ),
                "a layout edit must not deliver a frame"
            );
            assert_eq!(kernel.render_epoch().current(), epoch);
        }
        kernel.shutdown();
    }

    #[test]
    fn rejected_batch_restores_cache_even_after_a_curve_edit() {
        let source = NodeId(1);
        let viewer = NodeId(2);
        let mut dag = Dag::new();
        dag.add_node(source, "Constant").unwrap();
        dag.add_node(viewer, "Viewer").unwrap();
        dag.connect(source, viewer, PortId(0)).unwrap();
        let ctx = EvalContext::new();
        let governor = MemoryGovernor::new(usize::MAX);
        let epoch = RenderEpoch::new();
        let frame = dag
            .evaluate_pull(viewer, &ctx, &governor, &epoch, 0)
            .unwrap();
        let hash = dag.compute_op_hash(viewer, &ctx).unwrap();
        let rejected = UndoableCommand::Batch(vec![
            UndoableCommand::SetKnobCurve {
                node: source,
                name: "gain".into(),
                curves: vec![AnimationCurve::from_constant(2.0)],
                previous: vec![],
            },
            UndoableCommand::ConnectEdge {
                from_node: viewer,
                from_port: PortId(0),
                to_node: source,
                to_port: PortId(0),
            },
        ]);
        let (events, rx) = unbounded();
        let mut undo = UndoStack::new();
        assert_eq!(
            apply_and_record(&mut dag, &mut undo, &events, rejected),
            None
        );
        assert!(matches!(
            rx.try_recv(),
            Ok(KernelEvent::CommandFailed { .. })
        ));
        assert!(!undo.can_undo());
        assert!(Arc::ptr_eq(&dag.cache()[&hash].packet, &frame));
        assert_eq!(dag.compute_op_hash(viewer, &ctx).unwrap(), hash);
    }

    #[test]
    fn set_time_updates_the_render_context() {
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let node = NodeId(9);

        kernel
            .send(KernelMessage::Execute(UndoableCommand::AddNode {
                id: node,
                kind: "TimeProbe".to_string(),
                x: 0.0,
                y: 0.0,
            }))
            .expect("add TimeProbe");
        assert!(matches!(
            next_event(&kernel),
            KernelEvent::Applied(UndoableCommand::AddNode { .. })
        ));

        kernel.send(KernelMessage::SetTime(42.0)).expect("set time");
        assert!(matches!(next_event(&kernel), KernelEvent::EpochChanged(_)));

        kernel
            .send(KernelMessage::SetViewerNode(Some(node)))
            .expect("bind viewer");

        let frame = kernel
            .frames()
            .recv_timeout(Duration::from_secs(5))
            .expect("the viewer should render with the new time");
        let time = frame.packet.get::<Time>().expect("probe emits Time");
        assert_eq!(time.0, 42.0);

        kernel.shutdown();
    }

    #[test]
    fn trigger_render_invalidates_external_data_cache() {
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let node = NodeId(11);
        EXTERNAL_EVALS.store(0, Ordering::SeqCst);

        kernel
            .send(KernelMessage::Execute(UndoableCommand::AddNode {
                id: node,
                kind: "ExternalProbe".to_string(),
                x: 0.0,
                y: 0.0,
            }))
            .expect("add ExternalProbe");
        assert!(matches!(
            next_event(&kernel),
            KernelEvent::Applied(UndoableCommand::AddNode { .. })
        ));

        kernel
            .send(KernelMessage::SetViewerNode(Some(node)))
            .expect("bind viewer");

        let first = kernel
            .frames()
            .recv_timeout(Duration::from_secs(5))
            .expect("first frame");
        assert_eq!(first.packet.get::<u32>(), Some(&0));

        // A plain render request is served from the op-hash cache.
        kernel
            .send(KernelMessage::RequestRender)
            .expect("request render");
        let cached = kernel
            .frames()
            .recv_timeout(Duration::from_secs(5))
            .expect("cached frame");
        assert_eq!(cached.packet.get::<u32>(), Some(&0));

        // External data changed, so TriggerRender must drop the cache.
        kernel
            .send(KernelMessage::TriggerRender)
            .expect("trigger render");
        let refreshed = kernel
            .frames()
            .recv_timeout(Duration::from_secs(5))
            .expect("refreshed frame");
        assert_eq!(refreshed.packet.get::<u32>(), Some(&1));

        kernel.shutdown();
    }

    fn set_knob(name: &str, value: f32, previous: f32) -> UndoableCommand {
        UndoableCommand::SetKnob {
            node: NodeId(1),
            knob: name.to_string(),
            value: KnobValue::Float(value as f64),
            previous: KnobValue::Float(previous as f64),
        }
    }

    #[test]
    fn consecutive_set_knobs_coalesce_into_one_undo_step() {
        let mut stack = UndoStack::new();
        stack.push(set_knob("gain", 1.0, 0.0));
        stack.push(set_knob("gain", 2.0, 1.0));
        stack.push(set_knob("gain", 3.0, 2.0));

        let undone = stack.undo().expect("one coalesced step");
        match undone {
            UndoableCommand::SetKnob {
                value, previous, ..
            } => {
                assert_eq!(value, KnobValue::Float(3.0));
                assert_eq!(previous, KnobValue::Float(0.0));
            }
            other => panic!("expected SetKnob, got {other:?}"),
        }
        assert!(!stack.can_undo(), "the drag must undo in one step");
    }

    /// A drag gesture that lasts longer than the 400 ms window still collapses
    /// into one undo step, because each coalesced push refreshes the timer.
    #[test]
    fn long_move_gesture_still_coalesces_into_one_undo_step() {
        let mut stack = UndoStack::new();
        let step = std::time::Duration::from_millis(250);

        stack.push(UndoableCommand::MoveNode {
            id: NodeId(1),
            from_x: 0.0,
            from_y: 0.0,
            to_x: 10.0,
            to_y: 10.0,
        });
        std::thread::sleep(step);
        stack.push(UndoableCommand::MoveNode {
            id: NodeId(1),
            from_x: 10.0,
            from_y: 10.0,
            to_x: 20.0,
            to_y: 20.0,
        });
        std::thread::sleep(step);
        stack.push(UndoableCommand::MoveNode {
            id: NodeId(1),
            from_x: 20.0,
            from_y: 20.0,
            to_x: 30.0,
            to_y: 30.0,
        });

        // 500 ms of gesture, but no gap exceeded the window.
        let undone = stack.undo().expect("one coalesced step");
        match undone {
            UndoableCommand::MoveNode {
                from_x,
                from_y,
                to_x,
                to_y,
                ..
            } => {
                assert_eq!((from_x, from_y), (0.0, 0.0), "earliest from is kept");
                assert_eq!((to_x, to_y), (30.0, 30.0), "latest to is kept");
            }
            other => panic!("expected MoveNode, got {other:?}"),
        }
        assert!(!stack.can_undo(), "a long drag must still undo in one step");
    }

    /// A drag paused for longer than the window must still collapse into one
    /// undo step, because every frame of the gesture carries the same origin.
    #[test]
    fn same_drag_origin_coalesces_across_a_long_pause() {
        let mut stack = UndoStack::new();

        stack.push(UndoableCommand::MoveNode {
            id: NodeId(1),
            from_x: 0.0,
            from_y: 0.0,
            to_x: 10.0,
            to_y: 10.0,
        });
        // Longer than COALESCE_WINDOW_MS while the button is still held.
        std::thread::sleep(std::time::Duration::from_millis(COALESCE_WINDOW_MS + 100));
        stack.push(UndoableCommand::MoveNode {
            id: NodeId(1),
            from_x: 0.0,
            from_y: 0.0,
            to_x: 25.0,
            to_y: 25.0,
        });

        let undone = stack.undo().expect("one coalesced step");
        match undone {
            UndoableCommand::MoveNode {
                from_x,
                from_y,
                to_x,
                to_y,
                ..
            } => {
                assert_eq!((from_x, from_y), (0.0, 0.0));
                assert_eq!((to_x, to_y), (25.0, 25.0));
            }
            other => panic!("expected MoveNode, got {other:?}"),
        }
        assert!(!stack.can_undo(), "the pause must not split the gesture");
    }

    #[test]
    fn coalescing_stops_at_different_knobs_and_redo_branches() {
        let mut stack = UndoStack::new();
        stack.push(set_knob("gain", 1.0, 0.0));
        stack.push(set_knob("gamma", 2.0, 1.0));
        assert!(stack.undo().is_some());
        assert!(stack.undo().is_some());
        assert!(!stack.can_undo());

        // A redo branch means the previous entry no longer describes the world.
        stack.push(set_knob("gain", 1.0, 0.0));
        let _ = stack.undo();
        assert!(stack.can_redo());
        stack.push(set_knob("gain", 4.0, 1.0));
        assert!(!stack.can_redo(), "a new edit clears the redo branch");
        assert!(stack.undo().is_some());
        assert!(
            !stack.can_undo(),
            "the pre-undo command was already consumed"
        );
    }

    #[test]
    fn background_viewer_renders_after_set_viewer_node() {
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");

        kernel
            .send(KernelMessage::SetBaseContext(EvalContext::new()))
            .expect("base context");
        kernel
            .send(KernelMessage::Execute(UndoableCommand::AddNode {
                id: NodeId(1),
                kind: "Constant".to_string(),
                x: 0.0,
                y: 0.0,
            }))
            .expect("add node");
        kernel
            .send(KernelMessage::SetViewerNode(Some(NodeId(1))))
            .expect("set viewer");

        let frame = kernel
            .frames()
            .recv_timeout(Duration::from_secs(5))
            .expect("viewer should render automatically");

        assert_eq!(frame.node, Some(NodeId(1)));
        assert_eq!(frame.packet.get::<u32>(), Some(&7));

        kernel.shutdown();
    }

    fn remove_node(id: NodeId, kind: &str) -> UndoableCommand {
        UndoableCommand::RemoveNode {
            id,
            kind: kind.to_string(),
            x: 0.0,
            y: 0.0,
            disabled: false,
            knobs: Box::new(KnobTable::new()),
            expressions: BTreeMap::new(),
            clone_source: None,
            group_source: None,
            edges: Vec::new(),
        }
    }

    #[test]
    fn render_viewer_clears_when_the_upstream_wire_is_detached() {
        let (events_tx, _events_rx) = unbounded();
        let mut dag = Dag::new();
        dag.add_node(NodeId(1), "Constant").unwrap();
        dag.add_node(NodeId(2), "Viewer").unwrap();
        dag.connect_edge(Edge::new(NodeId(1), PortId(0), NodeId(2), PortId(0)))
            .unwrap();

        let mut viewer = Some(NodeId(2));
        let mut displayed = None;
        let governor = MemoryGovernor::new(usize::MAX);
        let epoch = RenderEpoch::new();
        let context = EvalContext::new();

        let frame = render_viewer(
            &mut dag,
            &mut viewer,
            &mut displayed,
            &context,
            &governor,
            &epoch,
            &events_tx,
        )
        .expect_frame("a wired Viewer renders");
        assert_eq!(frame.node, Some(NodeId(2)));
        assert!(!frame.is_cleared(), "the Constant must reach the viewer");
        assert_eq!(frame.packet.get::<u32>(), Some(&7));
        assert_eq!(displayed, Some(NodeId(2)));

        // Detaching the upstream wire must clear the image instead of leaving
        // the last frame frozen on screen.
        dag.apply_command(UndoableCommand::DisconnectEdge {
            from_node: NodeId(1),
            from_port: PortId(0),
            to_node: NodeId(2),
            to_port: PortId(0),
        })
        .unwrap();

        let cleared = render_viewer(
            &mut dag,
            &mut viewer,
            &mut displayed,
            &context,
            &governor,
            &epoch,
            &events_tx,
        )
        .expect_frame("an unconnected Viewer clears");
        assert!(cleared.is_cleared(), "the viewer must go blank");
        assert_eq!(cleared.node, Some(NodeId(2)));
        assert_eq!(displayed, None);
    }

    #[test]
    fn render_viewer_clears_an_unbound_viewer_only_when_it_had_content() {
        let (events_tx, _events_rx) = unbounded();
        let mut dag = Dag::new();
        let mut viewer = None;
        let mut displayed = None;
        let governor = MemoryGovernor::new(usize::MAX);
        let epoch = RenderEpoch::new();
        let context = EvalContext::new();

        assert!(
            render_viewer(
                &mut dag,
                &mut viewer,
                &mut displayed,
                &context,
                &governor,
                &epoch,
                &events_tx,
            )
            .is_none(),
            "a viewer that never showed anything has nothing to clear"
        );

        // Pretend the UI is still showing a frame from a node that just lost
        // its binding: the next render must clear it.
        displayed = Some(NodeId(3));
        let cleared = render_viewer(
            &mut dag,
            &mut viewer,
            &mut displayed,
            &context,
            &governor,
            &epoch,
            &events_tx,
        )
        .expect_frame("the stale image is cleared");
        assert!(cleared.is_cleared());
        assert_eq!(cleared.node, None);
        assert_eq!(displayed, None);
    }

    #[test]
    fn deleting_the_viewer_target_clears_the_kernel_viewer() {
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let node = NodeId(41);

        kernel
            .send(KernelMessage::Execute(UndoableCommand::AddNode {
                id: node,
                kind: "Constant".to_string(),
                x: 0.0,
                y: 0.0,
            }))
            .expect("add node");
        assert!(matches!(next_event(&kernel), KernelEvent::Applied(_)));

        kernel
            .send(KernelMessage::SetViewerNode(Some(node)))
            .expect("bind viewer");
        match next_event(&kernel) {
            KernelEvent::ViewerChanged(Some(id)) => assert_eq!(id, node),
            other => panic!("expected ViewerChanged(Some), got {other:?}"),
        }

        let frame = kernel
            .frames()
            .recv_timeout(Duration::from_secs(5))
            .expect("live viewer frame");
        assert_eq!(frame.node, Some(node));

        // Deleting the viewed node must clear the binding, not panic or render.
        kernel
            .send(KernelMessage::Execute(remove_node(node, "Constant")))
            .expect("remove node");

        let cleared = kernel
            .frames()
            .recv_timeout(Duration::from_secs(5))
            .expect("the viewer should be cleared");
        assert_eq!(cleared.node, None);
        assert!(cleared.packet.is_empty());

        let events: Vec<KernelEvent> = kernel.events().try_iter().collect();
        assert!(
            events
                .iter()
                .any(|event| matches!(event, KernelEvent::ViewerChanged(None))),
            "the UI must be told the viewer was cleared: {events:?}"
        );

        kernel.shutdown();
    }

    #[test]
    fn route_nuke_viewer_creates_reuses_and_rewires_a_viewer() {
        let (events_tx, events_rx) = unbounded();
        let mut dag = Dag::new();
        dag.add_node(NodeId(1), "Constant").unwrap();
        dag.add_node(NodeId(2), "Constant").unwrap();
        let mut undo = UndoStack::new();

        let viewer = route_nuke_viewer(&mut dag, &mut undo, &events_tx, NodeId(1), (5.0, 125.0))
            .expect("routing should create a Viewer");
        let node = dag.node(viewer).expect("Viewer node exists");
        assert_eq!(node.kind, "Viewer");
        assert_eq!((node.x, node.y), (5.0, 125.0));
        assert!(undo.can_undo(), "creating the Viewer is undoable");

        let edges: Vec<_> = dag
            .edges()
            .filter(|edge| edge.to_node == viewer)
            .copied()
            .collect();
        assert_eq!(edges.len(), 1);
        assert_eq!(edges[0].from_node, NodeId(1));
        assert_eq!(edges[0].to_port, PortId(0));

        let events: Vec<KernelEvent> = events_rx.try_iter().collect();
        assert!(
            events.iter().any(|event| matches!(
                event,
                KernelEvent::Applied(UndoableCommand::Batch(cmds))
                    if cmds.iter().any(|cmd| matches!(
                        cmd,
                        UndoableCommand::AddNode { kind, x, y, .. }
                            if kind == "Viewer" && *x == 5.0 && *y == 125.0
                    ))
            )),
            "the created Viewer must be reported: {events:?}"
        );
        assert!(
            events.iter().any(|event| matches!(
                event,
                KernelEvent::Applied(UndoableCommand::Batch(cmds))
                    if cmds.iter().any(|cmd| matches!(
                        cmd,
                        UndoableCommand::ConnectEdge {
                            from_node,
                            to_node,
                            to_port,
                            ..
                        } if *from_node == NodeId(1) && *to_port == PortId(0)
                    ))
            )),
            "the Viewer must be wired to the target: {events:?}"
        );

        // Routing another node reuses the Viewer and replaces port 0.
        let again = route_nuke_viewer(&mut dag, &mut undo, &events_tx, NodeId(2), (99.0, 99.0))
            .expect("routing should reuse the Viewer");
        assert_eq!(again, viewer);
        assert_eq!(dag.node_count(), 3, "no second Viewer may be created");

        let inputs: Vec<_> = dag
            .edges()
            .filter(|edge| edge.to_node == viewer && edge.to_port == PortId(0))
            .copied()
            .collect();
        assert_eq!(inputs.len(), 1, "port 0 must have exactly one input");
        assert_eq!(inputs[0].from_node, NodeId(2));

        // Routing a Viewer at itself simply binds it.
        assert_eq!(
            route_nuke_viewer(&mut dag, &mut undo, &events_tx, viewer, (0.0, 0.0)),
            Some(viewer)
        );
        assert_eq!(dag.node_count(), 3);
    }

    #[test]
    fn route_nuke_viewer_binds_and_renders_the_physical_viewer() {
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let target = NodeId(51);

        kernel
            .send(KernelMessage::Execute(UndoableCommand::AddNode {
                id: target,
                kind: "Constant".to_string(),
                x: 0.0,
                y: 0.0,
            }))
            .expect("add node");
        assert!(matches!(next_event(&kernel), KernelEvent::Applied(_)));

        kernel
            .send(KernelMessage::RouteNukeViewer {
                target_node: target,
                fallback_pos: (12.0, 132.0),
            })
            .expect("route viewer");

        let mut viewer = None;
        loop {
            match next_event(&kernel) {
                KernelEvent::Applied(UndoableCommand::Batch(cmds)) => {
                    for cmd in &cmds {
                        match cmd {
                            UndoableCommand::AddNode { id, kind, x, y, .. } if kind == "Viewer" => {
                                assert_eq!((*x, *y), (12.0, 132.0));
                                viewer = Some(*id);
                            }
                            UndoableCommand::ConnectEdge {
                                from_node,
                                to_node,
                                to_port,
                                ..
                            } => {
                                assert_eq!(*from_node, target);
                                assert_eq!(*to_port, PortId(0));
                                assert_eq!(Some(*to_node), viewer);
                            }
                            _ => {}
                        }
                    }
                }
                KernelEvent::ViewerChanged(Some(id)) => assert_eq!(Some(id), viewer),
                KernelEvent::EpochChanged(_) => break,
                _ => {}
            }
        }

        let frame = kernel
            .frames()
            .recv_timeout(Duration::from_secs(5))
            .expect("the physical Viewer should render");
        assert_eq!(frame.node, viewer);
        assert_eq!(frame.packet.get::<u32>(), Some(&7));

        kernel.shutdown();
    }

    /// A probe cartridge that echoes a Float knob as its u32 output, so knob
    /// changes are visible in rendered frames.
    struct KnobEchoProbe {
        value: f64,
    }

    impl crate::types::NodeTrait for KnobEchoProbe {
        fn evaluate(&self, ctx: &EvalContext, _inputs: &[Packet]) -> Result<Packet, NodeError> {
            let binding = KnobTable::new();
            let knobs = ctx.knobs().unwrap_or(&binding);
            let value = match knobs.get("value") {
                Some(KnobValue::Float(v)) => *v as u32,
                _ => 0,
            };
            let mut packet = Packet::new();
            packet.insert(value);
            Ok(packet)
        }

        fn serialize_to_tcl(&self) -> String {
            format!("KnobEcho {}", self.value)
        }
    }

    fn knob_echo_factory() -> Arc<dyn crate::types::NodeTrait> {
        Arc::new(KnobEchoProbe { value: 0.0 })
    }

    inventory::submit! {
        NodeCartridgeDescriptor {
            kind: "KnobEcho",
            default_knobs: || {
                let mut knobs = KnobTable::new();
                knobs.insert("value", KnobValue::Float(0.0));
                knobs
            },
            factory: knob_echo_factory,
        }
    }

    /// Auto-key drags send `Batch([SetKnob, SetKnobCurve])` twice per UI frame.
    /// The batch drain must collapse those bursts the same way it collapses
    /// plain `SetKnob` drags, keeping the newest value and curves.
    #[test]
    fn batch_drain_coalesces_consecutive_auto_key_batches() {
        let knob_batch = |value: f64, key: f64| {
            KernelMessage::Execute(UndoableCommand::Batch(vec![
                UndoableCommand::SetKnob {
                    node: NodeId(2),
                    knob: "mix".to_string(),
                    value: KnobValue::Float(value),
                    previous: KnobValue::Float(0.0),
                },
                UndoableCommand::SetKnobCurve {
                    node: NodeId(2),
                    name: "mix".to_string(),
                    curves: vec![AnimationCurve {
                        keys: vec![Keyframe::new(1.0, key, InterpMode::Smooth)],
                    }],
                    previous: Vec::new(),
                },
            ]))
        };

        let coalesced = coalesce_batch(vec![
            knob_batch(0.1, 0.1),
            knob_batch(0.2, 0.2),
            knob_batch(0.3, 0.3),
        ]);

        assert_eq!(coalesced.len(), 1, "the whole burst must collapse to one");
        match &coalesced[0] {
            KernelMessage::Execute(UndoableCommand::Batch(cmds)) => match (&cmds[0], &cmds[1]) {
                (
                    UndoableCommand::SetKnob { value, .. },
                    UndoableCommand::SetKnobCurve { curves, .. },
                ) => {
                    assert!(
                        matches!(value, KnobValue::Float(v) if (v - 0.3).abs() < 1e-9),
                        "the newest knob value must survive, got {value:?}"
                    );
                    assert!(
                        (curves[0].keys[0].value - 0.3).abs() < 1e-9,
                        "the newest curve must survive, got {:?}",
                        curves[0].keys[0].value
                    );
                }
                other => panic!("unexpected batch shape: {other:?}"),
            },
            other => panic!("expected one coalesced batch, got {other:?}"),
        }
    }

    #[test]
    fn batch_drain_coalesces_consecutive_set_knobs() {
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let node = NodeId(21);

        kernel
            .send(KernelMessage::Execute(UndoableCommand::AddNode {
                id: node,
                kind: "KnobEcho".to_string(),
                x: 0.0,
                y: 0.0,
            }))
            .expect("add KnobEcho");
        assert!(matches!(
            next_event(&kernel),
            KernelEvent::Applied(UndoableCommand::AddNode { .. })
        ));

        kernel
            .send(KernelMessage::SetViewerNode(Some(node)))
            .expect("bind viewer");

        let _first_frame = kernel
            .frames()
            .recv_timeout(Duration::from_secs(5))
            .expect("initial frame");

        // Fire 20 SetKnob messages in rapid succession. They should arrive in
        // a single batch and be coalesced so only the last value is evaluated.
        for i in 1..=20u32 {
            kernel
                .send(KernelMessage::Execute(UndoableCommand::SetKnob {
                    node,
                    knob: "value".to_string(),
                    value: KnobValue::Float(i as f64),
                    previous: KnobValue::Float((i - 1) as f64),
                }))
                .expect("send SetKnob");
        }

        // Drain all events: the burst must collapse instead of applying 20
        // separate knob edits. The worker may wake for the first message
        // before the rest arrive, so allow two slices -- never one per edit.
        let mut applied_knobs = 0u32;
        let mut final_value: Option<u32> = None;
        for _ in 0..50 {
            match kernel.events().recv_timeout(Duration::from_millis(100)) {
                Ok(KernelEvent::Applied(UndoableCommand::SetKnob {
                    node: n,
                    knob,
                    value,
                    ..
                })) if n == node && knob == "value" => {
                    applied_knobs += 1;
                    if let KnobValue::Float(v) = value {
                        final_value = Some(v as u32);
                    }
                }
                Ok(KernelEvent::EpochChanged(_)) => {}
                Ok(_) => {}
                Err(_) => break,
            }
        }

        assert!(
            applied_knobs <= 2,
            "20 rapid SetKnobs must coalesce instead of applying 20 times, got {applied_knobs}"
        );
        assert_eq!(
            final_value,
            Some(20),
            "final rendered value must be the 20th knob value, got {final_value:?}"
        );

        // The rendered frame must reflect the coalesced final value.
        let frame = kernel
            .frames()
            .recv_timeout(Duration::from_secs(5))
            .expect("coalesced render frame");
        assert_eq!(frame.packet.get::<u32>(), Some(&20));

        kernel.shutdown();
    }

    #[test]
    fn batch_drain_coalesces_consecutive_knob_expressions() {
        let messages = coalesce_batch(vec![
            KernelMessage::Execute(UndoableCommand::SetKnobExpression {
                node: NodeId(2),
                knob: "mix".to_string(),
                expression: Some("gain".to_string()),
                previous: None,
            }),
            KernelMessage::Execute(UndoableCommand::SetKnobExpression {
                node: NodeId(2),
                knob: "mix".to_string(),
                expression: Some("gain * 2".to_string()),
                previous: Some("gain".to_string()),
            }),
        ]);
        assert_eq!(messages.len(), 1, "expression burst must collapse");
        match &messages[0] {
            KernelMessage::Execute(UndoableCommand::SetKnobExpression {
                expression,
                previous,
                ..
            }) => {
                assert_eq!(expression.as_deref(), Some("gain * 2"));
                assert_eq!(previous, &None, "earliest previous must survive");
            }
            other => panic!("expected SetKnobExpression, got {other:?}"),
        }
    }

    #[test]
    fn kernel_executes_live_expressions_and_clone_links_with_undo_redo() {
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let root = NodeId(1);
        let driver = NodeId(2);
        let clone = NodeId(3);
        let applied = |kernel: &KernelHandle| loop {
            if let KernelEvent::Applied(command) = next_event(kernel) {
                return command;
            }
        };

        kernel
            .send(KernelMessage::Execute(UndoableCommand::AddNode {
                id: root,
                kind: "KnobEcho".to_string(),
                x: 0.0,
                y: 0.0,
            }))
            .expect("add root");
        assert!(matches!(applied(&kernel), UndoableCommand::AddNode { .. }));
        kernel
            .send(KernelMessage::Execute(UndoableCommand::AddNode {
                id: driver,
                kind: "KnobEcho".to_string(),
                x: 100.0,
                y: 0.0,
            }))
            .expect("add driver");
        assert!(matches!(applied(&kernel), UndoableCommand::AddNode { .. }));

        kernel
            .send(KernelMessage::Execute(UndoableCommand::SetKnob {
                node: driver,
                knob: "value".to_string(),
                value: KnobValue::Float(3.0),
                previous: KnobValue::Float(0.0),
            }))
            .expect("set driver value");
        assert!(matches!(applied(&kernel), UndoableCommand::SetKnob { .. }));

        kernel
            .send(KernelMessage::Execute(UndoableCommand::SetKnobExpression {
                node: root,
                knob: "value".to_string(),
                expression: Some("[value KnobEcho2.value] * 2 + frame".to_string()),
                previous: None,
            }))
            .expect("set expression");
        match applied(&kernel) {
            UndoableCommand::SetKnobExpression {
                node,
                knob,
                expression,
                previous,
            } => {
                assert_eq!(node, root);
                assert_eq!(knob, "value");
                assert_eq!(
                    expression.as_deref(),
                    Some("[value KnobEcho2.value] * 2 + frame")
                );
                assert_eq!(previous, None);
            }
            other => panic!("expected SetKnobExpression, got {other:?}"),
        }

        kernel.send(KernelMessage::SetTime(5.0)).expect("set time");
        assert!(matches!(next_event(&kernel), KernelEvent::EpochChanged(_)));
        kernel
            .send(KernelMessage::SetViewerNode(Some(root)))
            .expect("bind viewer");
        assert!(matches!(
            next_event(&kernel),
            KernelEvent::ViewerChanged(Some(id)) if id == root
        ));
        let frame = kernel
            .frames()
            .recv_timeout(Duration::from_secs(5))
            .expect("expression frame");
        assert_eq!(frame.packet.get::<u32>(), Some(&11));

        kernel.send(KernelMessage::Undo).expect("undo expression");
        assert!(matches!(
            next_event(&kernel),
            KernelEvent::Undone(UndoableCommand::SetKnobExpression { .. })
        ));
        let frame = kernel
            .frames()
            .recv_timeout(Duration::from_secs(5))
            .expect("undone expression frame");
        assert_eq!(frame.packet.get::<u32>(), Some(&0));

        kernel.send(KernelMessage::Redo).expect("redo expression");
        assert!(matches!(
            next_event(&kernel),
            KernelEvent::Redone(UndoableCommand::SetKnobExpression { .. })
        ));
        let frame = kernel
            .frames()
            .recv_timeout(Duration::from_secs(5))
            .expect("redone expression frame");
        assert_eq!(frame.packet.get::<u32>(), Some(&11));

        kernel
            .send(KernelMessage::Execute(UndoableCommand::SetKnob {
                node: driver,
                knob: "value".to_string(),
                value: KnobValue::Float(4.0),
                previous: KnobValue::Float(3.0),
            }))
            .expect("update driver");
        assert!(matches!(applied(&kernel), UndoableCommand::SetKnob { .. }));
        kernel
            .send(KernelMessage::RequestRender)
            .expect("request render");
        let frame = kernel
            .frames()
            .recv_timeout(Duration::from_secs(5))
            .expect("re-evaluated expression frame");
        assert_eq!(frame.packet.get::<u32>(), Some(&13));

        kernel
            .send(KernelMessage::Execute(UndoableCommand::AddNode {
                id: clone,
                kind: "KnobEcho".to_string(),
                x: 200.0,
                y: 0.0,
            }))
            .expect("add clone");
        assert!(matches!(applied(&kernel), UndoableCommand::AddNode { .. }));
        kernel
            .send(KernelMessage::Execute(UndoableCommand::SetCloneSource {
                node: clone,
                source: Some(root),
                previous: None,
            }))
            .expect("link clone");
        match applied(&kernel) {
            UndoableCommand::SetCloneSource {
                node,
                source,
                previous,
            } => {
                assert_eq!(node, clone);
                assert_eq!(source, Some(root));
                assert_eq!(previous, None);
            }
            other => panic!("expected SetCloneSource, got {other:?}"),
        }
        kernel
            .send(KernelMessage::SetViewerNode(Some(clone)))
            .expect("bind clone viewer");
        assert!(matches!(
            next_event(&kernel),
            KernelEvent::ViewerChanged(Some(id)) if id == clone
        ));
        let frame = kernel
            .frames()
            .recv_timeout(Duration::from_secs(5))
            .expect("clone expression frame");
        assert_eq!(frame.packet.get::<u32>(), Some(&13));

        kernel
            .send(KernelMessage::Execute(UndoableCommand::SetCloneSource {
                node: root,
                source: Some(clone),
                previous: None,
            }))
            .expect("attempt clone cycle");
        assert!(matches!(
            next_event(&kernel),
            KernelEvent::CommandFailed {
                command: UndoableCommand::SetCloneSource { .. },
                ..
            }
        ));

        kernel.shutdown();
    }

    /// Monotonic op_id dirty tracking: push, mark_saved, undo, redo, branch.
    #[test]
    fn undo_stack_dirty_tracking_monotonic_op_id() {
        let mut stack = UndoStack::new();

        // Fresh stack is clean.
        assert!(!stack.is_dirty(), "fresh stack must be clean");
        assert_eq!(stack.current_op_id(), 0);

        // Push cmd A: becomes dirty.
        stack.push(set_knob("gain", 1.0, 0.0));
        assert!(stack.is_dirty(), "after push, stack is dirty");
        assert_eq!(stack.current_op_id(), 1);

        // Mark saved: becomes clean.
        stack.mark_saved();
        assert!(!stack.is_dirty(), "after mark_saved, stack is clean");

        // Undo: becomes dirty again.
        stack.undo();
        assert!(stack.is_dirty(), "after undo, stack is dirty");

        // Redo: becomes clean again.
        stack.redo();
        assert!(!stack.is_dirty(), "after redo, stack is clean");

        // Undo then push a different cmd B: same depth (1), new op_id, dirty.
        stack.undo();
        stack.push(set_knob("gamma", 2.0, 1.0));
        assert!(stack.is_dirty(), "after branch push, stack is dirty");
        assert_eq!(stack.current_op_id(), 2, "op_id must be monotonic");
    }

    /// clear_and_mark_clean resets the stack and dirty flag.
    #[test]
    fn undo_stack_clear_and_mark_clean() {
        let mut stack = UndoStack::new();
        stack.push(set_knob("gain", 1.0, 0.0));
        assert!(stack.is_dirty());

        stack.clear_and_mark_clean();
        assert!(
            !stack.is_dirty(),
            "after clear_and_mark_clean, stack is clean"
        );
        assert!(!stack.can_undo(), "undo stack is empty");
        assert!(!stack.can_redo(), "redo stack is empty");
        assert_eq!(stack.current_op_id(), 0);
    }

    /// Continuous `SetKnob` streams with epoch bumps must not starve the
    /// viewer render: the anti-starvation guard drains fresh commands before
    /// each retry and, once preempted once, renders with a fresh unshared
    /// epoch so at most one render is ever abandoned before a live frame
    /// delivers `FrameReady`. Undo still restores the original pre-drag value.
    #[test]
    fn kernel_loop_anti_starvation_delivers_frame_under_continuous_preemption() {
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let node = NodeId(31);

        kernel
            .send(KernelMessage::Execute(UndoableCommand::AddNode {
                id: node,
                kind: "KnobEcho".to_string(),
                x: 0.0,
                y: 0.0,
            }))
            .expect("add KnobEcho");
        assert!(matches!(
            next_event(&kernel),
            KernelEvent::Applied(UndoableCommand::AddNode { .. })
        ));

        kernel
            .send(KernelMessage::SetViewerNode(Some(node)))
            .expect("bind viewer");

        let _initial = kernel
            .frames()
            .recv_timeout(Duration::from_secs(5))
            .expect("initial frame");

        // Simulate a live drag: rapid SetKnob + BumpEpoch pairs, as the UI
        // thread does on every drag frame. Each bump preempts any in-flight
        // render; the anti-starvation guard must still deliver a frame.
        for i in 1..=15u32 {
            kernel
                .send(KernelMessage::Execute(UndoableCommand::SetKnob {
                    node,
                    knob: "value".to_string(),
                    value: KnobValue::Float(i as f64),
                    previous: KnobValue::Float(0.0),
                }))
                .expect("send SetKnob");
            kernel.send(KernelMessage::BumpEpoch).expect("bump epoch");
        }

        // A frame must be delivered despite the continuous preemption pressure.
        let frame = kernel
            .frames()
            .recv_timeout(Duration::from_secs(5))
            .expect("frame must be delivered under continuous preemption");
        assert_eq!(frame.node, Some(node));
        // The last SetKnob value (15) must be the one rendered, not a stale one.
        assert_eq!(frame.packet.get::<u32>(), Some(&15));

        // Undo must restore the original pre-drag value (0). Drain any stale
        // events left over from the drag burst (EpochChanged, MemoryStats,
        // PerfSnapshot, DirtyStateChanged), then wait for Undone.
        kernel.send(KernelMessage::Undo).expect("send undo");
        // Drain the event channel of any stale events first.
        while kernel.events().try_recv().is_ok() {}
        let mut seen_undone = false;
        for _ in 0..100 {
            match kernel.events().recv_timeout(Duration::from_millis(50)) {
                Ok(KernelEvent::Undone(UndoableCommand::SetKnob { .. })) => {
                    seen_undone = true;
                    break;
                }
                Ok(_) => {}
                Err(_) => break,
            }
        }
        assert!(seen_undone, "undo must produce an Undone(SetKnob) event");

        // After undo, a fresh render must show the restored value.
        kernel
            .send(KernelMessage::RequestRender)
            .expect("request render");
        let restored = kernel
            .frames()
            .recv_timeout(Duration::from_secs(5))
            .expect("restored frame after undo");
        assert_eq!(restored.packet.get::<u32>(), Some(&0));

        kernel.shutdown();
    }

    /// End-to-end regression test: `Constant -> Defocus -> Viewer` must
    /// render blurred frames under continuous knob drags, support remove +
    /// undo, and shut down cleanly without hanging the kernel worker.
    ///
    /// This guards against the `defocus_raster` per-pixel alpha extraction
    /// bug that caused `extract_padded_tile` to be called O(TILE_PIXELS)
    /// times per tile, hanging the worker thread indefinitely.
    #[test]
    fn defocus_on_checkerboard_renders_deletes_undoes_and_shuts_down_without_hanging() {
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");

        let source = NodeId(101);
        let defocus = NodeId(102);
        let viewer = NodeId(103);

        // Build Constant -> Defocus -> Viewer.
        kernel
            .send(KernelMessage::Execute(UndoableCommand::AddNode {
                id: source,
                kind: "Constant".to_string(),
                x: 0.0,
                y: 0.0,
            }))
            .expect("add Constant");
        assert!(matches!(
            next_event(&kernel),
            KernelEvent::Applied(UndoableCommand::AddNode { .. })
        ));

        kernel
            .send(KernelMessage::Execute(UndoableCommand::AddNode {
                id: defocus,
                kind: "Defocus".to_string(),
                x: 80.0,
                y: 0.0,
            }))
            .expect("add Defocus");
        assert!(matches!(
            next_event(&kernel),
            KernelEvent::Applied(UndoableCommand::AddNode { .. })
        ));

        kernel
            .send(KernelMessage::Execute(UndoableCommand::ConnectEdge {
                from_node: source,
                from_port: PortId(0),
                to_node: defocus,
                to_port: PortId(0),
            }))
            .expect("connect Constant -> Defocus");
        assert!(matches!(
            next_event(&kernel),
            KernelEvent::Applied(UndoableCommand::ConnectEdge { .. })
        ));

        kernel
            .send(KernelMessage::Execute(UndoableCommand::AddNode {
                id: viewer,
                kind: "Viewer".to_string(),
                x: 160.0,
                y: 0.0,
            }))
            .expect("add Viewer");
        assert!(matches!(
            next_event(&kernel),
            KernelEvent::Applied(UndoableCommand::AddNode { .. })
        ));

        kernel
            .send(KernelMessage::Execute(UndoableCommand::ConnectEdge {
                from_node: defocus,
                from_port: PortId(0),
                to_node: viewer,
                to_port: PortId(0),
            }))
            .expect("connect Defocus -> Viewer");
        assert!(matches!(
            next_event(&kernel),
            KernelEvent::Applied(UndoableCommand::ConnectEdge { .. })
        ));

        kernel
            .send(KernelMessage::SetViewerNode(Some(viewer)))
            .expect("bind viewer");
        kernel
            .send(KernelMessage::RequestRender)
            .expect("request render");

        // Drain any pending events, checking for crashes.
        let mut crash: Option<String> = None;
        while let Ok(event) = kernel.events().try_recv() {
            if let KernelEvent::NodeCrashed { node, message } = &event {
                crash = Some(format!("node {node:?}: {message}"));
            }
        }
        assert!(crash.is_none(), "node crashed during render: {crash:?}");

        // Wait for the initial frame.
        let initial = kernel
            .frames()
            .recv_timeout(Duration::from_secs(5))
            .expect("initial viewer frame");
        assert_eq!(initial.node, Some(viewer));
        assert!(
            !initial.is_cleared(),
            "initial constant frame must not be cleared"
        );

        // Rapid SetKnob drags: defocus 4.0 -> 7.75, aspect 1.0 -> 5.25,
        // bumping render_epoch on every frame like the live UI does.
        for i in 1..=10u32 {
            let defocus_val = 4.0 + (i as f64) * 0.375; // 4.0 -> 7.75
            let aspect_val = 1.0 + (i as f64) * 0.475; // 1.0 -> 5.25
            kernel
                .send(KernelMessage::Execute(UndoableCommand::SetKnob {
                    node: defocus,
                    knob: "defocus".to_string(),
                    value: KnobValue::Float(defocus_val),
                    previous: KnobValue::Float(4.0),
                }))
                .expect("send SetKnob defocus");
            kernel
                .send(KernelMessage::Execute(UndoableCommand::SetKnob {
                    node: defocus,
                    knob: "aspect".to_string(),
                    value: KnobValue::Float(aspect_val),
                    previous: KnobValue::Float(1.0),
                }))
                .expect("send SetKnob aspect");
            kernel.send(KernelMessage::BumpEpoch).expect("bump epoch");
        }

        // A genuinely blurred frame must be delivered within 5 seconds.
        let blurred = kernel
            .frames()
            .recv_timeout(Duration::from_secs(5))
            .expect("blurred defocus frame must arrive within 5s");
        assert_eq!(blurred.node, Some(viewer));
        assert!(!blurred.is_cleared(), "defocus frame must not be cleared");

        // Remove the Defocus node. First drain any stale SetKnob events from
        // the drag burst so the next non-infrastructure event is RemoveNode.
        while kernel.events().try_recv().is_ok() {}
        kernel
            .send(KernelMessage::Execute(UndoableCommand::RemoveNode {
                id: defocus,
                kind: "Defocus".to_string(),
                x: 80.0,
                y: 0.0,
                disabled: false,
                knobs: Box::default(),
                expressions: BTreeMap::new(),
                clone_source: None,
                group_source: None,
                edges: Vec::new(),
            }))
            .expect("send RemoveNode defocus");
        assert!(matches!(
            next_event(&kernel),
            KernelEvent::Applied(UndoableCommand::RemoveNode { .. })
        ));

        // Undo the removal.
        kernel.send(KernelMessage::Undo).expect("send undo");
        let mut seen_undone = false;
        for _ in 0..50 {
            match kernel.events().recv_timeout(Duration::from_millis(100)) {
                Ok(KernelEvent::Undone(UndoableCommand::RemoveNode { .. })) => {
                    seen_undone = true;
                    break;
                }
                Ok(_) => {}
                Err(_) => break,
            }
        }
        assert!(seen_undone, "undo must produce an Undone(RemoveNode) event");

        // A frame must be delivered after undo restores Defocus.
        let restored = kernel
            .frames()
            .recv_timeout(Duration::from_secs(5))
            .expect("frame after undo must arrive within 5s");
        assert_eq!(restored.node, Some(viewer));

        // Drop the kernel handle: shutdown must complete without hanging.
        // The epoch bump in `KernelHandle::drop` aborts any in-flight render.
        drop(kernel);
    }

    #[test]
    fn purge_cache_clears_dag_and_external_cache_and_emits_memory_stats() {
        let purger_called = Arc::new(AtomicUsize::new(0));
        let purger_flag = Arc::clone(&purger_called);

        let kernel = KernelHandle::spawn_with_governor(MemoryGovernor::new(usize::MAX))
            .expect("kernel thread should spawn");

        // Inject the external cache purger so PurgeCache can reach it without
        // tanova-kernel knowing about tanova-io.
        let mut ctx = EvalContext::new();
        ctx.insert(ExternalCachePurger(Arc::new(move || {
            purger_flag.fetch_add(1, Ordering::SeqCst);
        })));
        kernel
            .send(KernelMessage::SetBaseContext(ctx))
            .expect("set base context should reach the kernel");

        // Add a permit-allocating node and route a Viewer at it, then render
        // so the DAG cache holds a packet with a MemoryPermit.
        kernel
            .send(KernelMessage::Execute(UndoableCommand::AddNode {
                id: NodeId(1),
                kind: "PermitPurger".to_string(),
                x: 10.0,
                y: 10.0,
            }))
            .expect("send AddNode");
        kernel
            .send(KernelMessage::Execute(UndoableCommand::AddNode {
                id: NodeId(2),
                kind: "Viewer".to_string(),
                x: 60.0,
                y: 10.0,
            }))
            .expect("send AddNode viewer");
        kernel
            .send(KernelMessage::Execute(UndoableCommand::ConnectEdge {
                from_node: NodeId(1),
                from_port: PortId(0),
                to_node: NodeId(2),
                to_port: PortId(0),
            }))
            .expect("send ConnectEdge");
        kernel
            .send(KernelMessage::SetViewerNode(Some(NodeId(2))))
            .expect("send SetViewerNode");
        kernel
            .send(KernelMessage::BumpEpoch)
            .expect("send BumpEpoch");

        // Wait for the render to complete (MemoryStats is emitted after each render).
        let mut saw_memory_stats = false;
        for _ in 0..400 {
            match kernel.events().recv_timeout(Duration::from_millis(25)) {
                Ok(KernelEvent::MemoryStats { .. }) => {
                    saw_memory_stats = true;
                    break;
                }
                Ok(_) => {}
                Err(_) => break,
            }
        }
        assert!(
            saw_memory_stats,
            "kernel must emit MemoryStats after rendering the Viewer"
        );

        // Purge: clears the DAG cache, invokes the external purger, emits MemoryStats.
        kernel
            .send(KernelMessage::PurgeCache)
            .expect("send PurgeCache");

        let mut purger_was_called = false;
        for _ in 0..100 {
            match kernel.events().recv_timeout(Duration::from_millis(50)) {
                Ok(KernelEvent::MemoryStats { .. }) => {
                    purger_was_called = true;
                    break;
                }
                Ok(_) => {}
                Err(_) => break,
            }
        }
        assert!(
            purger_was_called,
            "ExternalCachePurger callback must run on PurgeCache"
        );
        assert_eq!(
            purger_called.load(Ordering::SeqCst),
            1,
            "external cache purger must be invoked exactly once"
        );

        kernel.shutdown();
    }
    struct WriteProbe {
        evaluated: Sender<i64>,
        blocked_frame: Option<i64>,
        release: Receiver<()>,
    }

    impl crate::types::NodeTrait for WriteProbe {
        fn evaluate(&self, ctx: &EvalContext, _: &[Packet]) -> Result<Packet, NodeError> {
            let exporting = ctx.contains::<RenderForExport>();
            let frame = ctx.time().unwrap_or_default();
            if exporting {
                self.evaluated
                    .send(frame as i64)
                    .expect("evaluation observer");
                if self.blocked_frame == Some(frame as i64) {
                    self.release
                        .recv_timeout(Duration::from_secs(5))
                        .expect("release pull");
                }
            }
            let mut packet = Packet::new();
            packet.insert((frame, ctx.proxy_scale(), exporting));
            Ok(packet)
        }

        fn serialize_to_tcl(&self) -> String {
            "Write {}".into()
        }
    }

    const WRITE_PROBE: NodeId = NodeId(1);

    fn write_probe(
        blocked_frame: Option<i64>,
        resolver: Option<FramePathResolver>,
        exporter: FrameExporter,
    ) -> (KernelHandle, Receiver<i64>, Sender<()>) {
        let kernel = KernelHandle::spawn().expect("kernel");
        let (evaluated, evaluations) = unbounded();
        let (release, resume) = unbounded();
        let mut context = EvalContext::new();
        context.insert(Time(42.0));
        context.insert(ProxyScale(0.25));
        context.insert(exporter);
        if let Some(resolver) = resolver {
            context.insert(resolver);
        }
        let mut dag = Dag::new();
        dag.add_node_with_implementation(
            WRITE_PROBE,
            "Write",
            Arc::new(WriteProbe {
                evaluated,
                blocked_frame,
                release: resume,
            }),
        )
        .expect("probe");
        kernel
            .send(KernelMessage::SetBaseContext(context))
            .expect("context");
        kernel
            .send(KernelMessage::ReplaceDag {
                dag: Box::new(dag),
                viewer_target: Some(WRITE_PROBE),
            })
            .expect("graph");
        assert_viewer_context(&kernel);
        while kernel.events().try_recv().is_ok() {}
        (kernel, evaluations, release)
    }

    fn assert_viewer_context(kernel: &KernelHandle) {
        let frame = kernel
            .frames()
            .recv_timeout(Duration::from_secs(5))
            .expect("Viewer refresh");
        assert_eq!(frame.proxy_scale, 0.25);
        assert_eq!(
            frame.packet.get::<(f64, f32, bool)>(),
            Some(&(42.0, 0.25, false))
        );
    }

    fn start_write(kernel: &KernelHandle, last: i64, step: i64, skip_existing: bool) {
        kernel
            .send(KernelMessage::StartWriteRender {
                node: WRITE_PROBE,
                first: 1,
                last,
                step,
                proxy_scale: 0.5,
                skip_existing,
            })
            .expect("start");
    }

    fn write_event(kernel: &KernelHandle) -> KernelEvent {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let event = kernel
                .events()
                .recv_deadline(deadline)
                .expect("export event");
            match event {
                KernelEvent::MemoryStats { .. }
                | KernelEvent::PerfSnapshot(_)
                | KernelEvent::NodeErrors(_)
                | KernelEvent::PlaybackCacheUpdated(_) => {}
                KernelEvent::DirtyStateChanged { .. }
                | KernelEvent::Applied(_)
                | KernelEvent::Undone(_) => panic!("export changed undo or dirty state: {event:?}"),
                _ => return event,
            }
        }
    }

    fn probe_exporter() -> (FrameExporter, Receiver<i64>) {
        let (exported, exports) = unbounded();
        let exporter = FrameExporter(Arc::new(move |packet, _, time| {
            assert_eq!(packet.get::<(f64, f32, bool)>(), Some(&(time, 0.5, true)));
            exported.send(time as i64).expect("export observer");
            Ok(PathBuf::from(format!("frame.{time}.exr")))
        }));
        (exporter, exports)
    }

    #[test]
    fn write_ticks_step_and_restore_viewer_context() {
        let (exporter, exports) = probe_exporter();
        let (kernel, evaluations, _release) = write_probe(None, None, exporter);
        // Skip requested without a resolver, so the exporter still sees all frames.
        start_write(&kernel, 6, 2, true);
        assert!(matches!(
            write_event(&kernel),
            KernelEvent::WriteStarted {
                node: WRITE_PROBE,
                first: 1,
                last: 6,
                step: 2,
                total_frames: 3,
            }
        ));
        for (index, frame) in [1, 3, 5].into_iter().enumerate() {
            assert!(matches!(write_event(&kernel), KernelEvent::WriteProgress {
                frame: actual, completed_frames, total_frames: 3, skipped: false, ..
            } if actual == frame && completed_frames == index + 1));
            assert!(
                matches!(write_event(&kernel), KernelEvent::WriteFrameRendered {
                frame: actual, ..
            } if i64::from(actual) == frame)
            );
        }
        assert!(matches!(
            write_event(&kernel),
            KernelEvent::WriteCompleted {
                frames_written: 3,
                ..
            }
        ));
        assert_eq!(evaluations.try_iter().collect::<Vec<_>>(), [1, 3, 5]);
        assert_eq!(exports.try_iter().collect::<Vec<_>>(), [1, 3, 5]);
        assert_viewer_context(&kernel);
        kernel.shutdown();
    }

    #[test]
    fn write_cancellation_during_pull_skips_export_and_preserves_dirty_state() {
        let (exporter, exports) = probe_exporter();
        let (kernel, evaluations, release) = write_probe(Some(2), None, exporter);
        start_write(&kernel, 4, 1, false);
        assert_eq!(
            evaluations
                .recv_timeout(Duration::from_secs(5))
                .expect("first"),
            1
        );
        assert_eq!(
            evaluations
                .recv_timeout(Duration::from_secs(5))
                .expect("second"),
            2
        );
        kernel.cancel_write_render();
        release.send(()).expect("unblock pull");
        assert!(matches!(
            write_event(&kernel),
            KernelEvent::WriteStarted { .. }
        ));
        assert!(matches!(
            write_event(&kernel),
            KernelEvent::WriteProgress { frame: 1, .. }
        ));
        assert!(matches!(
            write_event(&kernel),
            KernelEvent::WriteFrameRendered { frame: 1, .. }
        ));
        assert!(matches!(
            write_event(&kernel),
            KernelEvent::WriteCancelled {
                frames_written: 1,
                frames_skipped: 0,
                last_path: Some(_),
                ..
            }
        ));
        assert_viewer_context(&kernel);
        kernel.send(KernelMessage::Undo).expect("undo");
        kernel.send(KernelMessage::RequestRender).expect("barrier");
        assert_viewer_context(&kernel);
        assert!(kernel.events().try_iter().all(|event| matches!(
            event,
            KernelEvent::MemoryStats { .. }
                | KernelEvent::PerfSnapshot(_)
                | KernelEvent::NodeErrors(_)
                | KernelEvent::PlaybackCacheUpdated(_)
        )));
        assert_eq!(exports.try_iter().collect::<Vec<_>>(), [1]);
        assert!(evaluations.is_empty());
        kernel.shutdown();
    }

    #[test]
    fn write_job_mid_encode_cancel_emits_cancelled_not_failed() {
        let kernel = KernelHandle::spawn().expect("kernel");
        let (entered_tx, entered_rx) = unbounded();
        let (release_tx, release_rx) = unbounded();
        let (evaluated, _evaluations) = unbounded();
        let (_pull_tx, pull_rx) = unbounded();
        let saw_flag = Arc::new(AtomicBool::new(false));
        let saw_flag_for_exporter = Arc::clone(&saw_flag);

        let mut context = EvalContext::new();
        context.insert(Time(42.0));
        context.insert(ProxyScale(0.25));
        context.insert(ContextFrameExporter(Arc::new(move |_, _, ctx, _| {
            let cancel_flag = ctx
                .get::<crate::types::WriteCancelFlag>()
                .expect("ActiveWriteJob must attach WriteCancelFlag")
                .0
                .clone();
            entered_tx.send(()).expect("signal entered export");
            release_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("release export");
            assert!(
                cancel_flag.load(Ordering::SeqCst),
                "cancel_write_render must flip the context WriteCancelFlag"
            );
            saw_flag_for_exporter.store(true, Ordering::SeqCst);
            Err(NodeError::Cancelled)
        })));

        let mut dag = Dag::new();
        dag.add_node_with_implementation(
            WRITE_PROBE,
            "Write",
            Arc::new(WriteProbe {
                evaluated,
                blocked_frame: None,
                release: pull_rx,
            }),
        )
        .expect("probe");
        kernel
            .send(KernelMessage::SetBaseContext(context))
            .expect("context");
        kernel
            .send(KernelMessage::ReplaceDag {
                dag: Box::new(dag),
                viewer_target: Some(WRITE_PROBE),
            })
            .expect("graph");
        assert_viewer_context(&kernel);
        while kernel.events().try_recv().is_ok() {}

        start_write(&kernel, 3, 1, false);
        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("exporter entered");
        kernel.cancel_write_render();
        release_tx.send(()).expect("unblock exporter");

        assert!(matches!(
            write_event(&kernel),
            KernelEvent::WriteStarted { .. }
        ));
        assert!(matches!(
            write_event(&kernel),
            KernelEvent::WriteCancelled {
                frames_written: 0,
                frames_skipped: 0,
                last_path: None,
                ..
            }
        ));
        assert!(saw_flag.load(Ordering::SeqCst));
        assert!(kernel.events().try_iter().all(|event| !matches!(
            event,
            KernelEvent::WriteFailed { .. }
                | KernelEvent::WriteCompleted { .. }
                | KernelEvent::ScriptError { .. }
        )));
        kernel.shutdown();
    }

    #[test]
    fn write_job_cancel_flag_does_not_mask_genuine_exporter_failure() {
        let kernel = KernelHandle::spawn().expect("kernel");
        let (entered_tx, entered_rx) = unbounded();
        let (release_tx, release_rx) = unbounded();

        let mut context = EvalContext::new();
        context.insert(Time(42.0));
        context.insert(ProxyScale(0.25));
        context.insert(ContextFrameExporter(Arc::new(move |_, _, ctx, _| {
            let cancel_flag = ctx
                .get::<crate::types::WriteCancelFlag>()
                .expect("ActiveWriteJob must attach WriteCancelFlag")
                .0
                .clone();
            entered_tx.send(()).expect("signal entered export");
            release_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("release export");
            assert!(
                cancel_flag.load(Ordering::SeqCst),
                "cancel_write_render must flip the context WriteCancelFlag"
            );
            Err(NodeError::ExecutionFailed("disk full".into()))
        })));

        let mut dag = Dag::new();
        let (evaluated, _evaluations) = unbounded();
        let (_pull_tx, pull_rx) = unbounded();
        dag.add_node_with_implementation(
            WRITE_PROBE,
            "Write",
            Arc::new(WriteProbe {
                evaluated,
                blocked_frame: None,
                release: pull_rx,
            }),
        )
        .expect("probe");
        kernel
            .send(KernelMessage::SetBaseContext(context))
            .expect("context");
        kernel
            .send(KernelMessage::ReplaceDag {
                dag: Box::new(dag),
                viewer_target: Some(WRITE_PROBE),
            })
            .expect("graph");
        assert_viewer_context(&kernel);
        while kernel.events().try_recv().is_ok() {}

        start_write(&kernel, 3, 1, false);
        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("exporter entered");
        kernel.cancel_write_render();
        release_tx.send(()).expect("unblock exporter");

        assert!(matches!(
            write_event(&kernel),
            KernelEvent::WriteStarted { .. }
        ));
        let failed = write_event(&kernel);
        assert!(
            matches!(
                failed,
                KernelEvent::WriteFailed { frame: 1, ref message, .. }
                    if message.contains("disk full")
            ),
            "expected preserved diagnostic, got {failed:?}"
        );
        assert!(kernel.events().try_iter().all(|event| !matches!(
            event,
            KernelEvent::WriteCancelled { .. } | KernelEvent::WriteCompleted { .. }
        )));
        kernel.shutdown();
    }

    // A complete 1x1, uncompressed, single-channel scanline EXR, without an I/O crate.
    fn resume_exr_fixture() -> Vec<u8> {
        let mut file = vec![0x76, 0x2f, 0x31, 0x01, 2, 0, 0, 0];
        let mut attribute = |name: &[u8], ty: &[u8], payload: &[u8]| {
            file.extend(name);
            file.push(0);
            file.extend(ty);
            file.push(0);
            file.extend((payload.len() as u32).to_le_bytes());
            file.extend(payload);
        };
        attribute(
            b"channels",
            b"chlist",
            b"Y\0\x02\0\0\0\0\0\0\0\x01\0\0\0\x01\0\0\0\0",
        );
        attribute(b"compression", b"compression", &[0]);
        attribute(b"dataWindow", b"box2i", &[0; 16]);
        attribute(b"displayWindow", b"box2i", &[0; 16]);
        attribute(b"lineOrder", b"lineOrder", &[0]);
        attribute(b"pixelAspectRatio", b"float", &1.0_f32.to_le_bytes());
        attribute(b"screenWindowCenter", b"v2f", &[0; 8]);
        attribute(b"screenWindowWidth", b"float", &1.0_f32.to_le_bytes());
        file.push(0);
        file.extend((file.len() as u64 + 8).to_le_bytes());
        file.extend(0_i32.to_le_bytes());
        file.extend(4_u32.to_le_bytes());
        file.extend(0.0_f32.to_le_bytes());
        file
    }

    #[test]
    fn write_resume_skips_a_valid_exr_and_renders_garbage_and_truncated_headers() {
        let root =
            std::env::temp_dir().join(format!("tanova-resume-corrupt-{}", std::process::id()));
        std::fs::create_dir_all(&root).expect("fixture directory");
        let valid = resume_exr_fixture();
        std::fs::write(root.join("1.exr"), &valid).expect("complete EXR");
        std::fs::write(
            root.join("2.exr"),
            b"not an EXR; definitely nonempty and more than 32 bytes",
        )
        .expect("corrupt EXR");
        std::fs::write(root.join("3.exr"), &valid[..48]).expect("cut off mid-header");
        let resolver_root = root.clone();
        let resolver = FramePathResolver(Arc::new(move |_, time| {
            resolver_root.join(format!("{time}.exr"))
        }));
        let exports_root = root.clone();
        let exporter = FrameExporter(Arc::new(move |_, _, time| {
            let path = exports_root.join(format!("{time}.exr"));
            std::fs::write(&path, resume_exr_fixture())
                .map_err(|error| NodeError::Other(error.to_string()))?;
            Ok(path)
        }));
        let (kernel, evaluations, _release) = write_probe(None, Some(resolver), exporter);
        start_write(&kernel, 3, 1, true);
        assert!(matches!(
            write_event(&kernel),
            KernelEvent::WriteStarted { .. }
        ));
        for (expected, should_skip) in [(1, true), (2, false), (3, false)] {
            assert!(
                matches!(write_event(&kernel), KernelEvent::WriteProgress { frame, skipped, .. }
                if frame == expected && skipped == should_skip)
            );
            assert!(matches!(
                write_event(&kernel),
                KernelEvent::WriteFrameRendered { .. }
            ));
        }
        assert!(matches!(
            write_event(&kernel),
            KernelEvent::WriteCompleted {
                frames_written: 2,
                ..
            }
        ));
        assert_eq!(evaluations.try_iter().collect::<Vec<_>>(), [2, 3]);
        kernel.shutdown();
        for frame in 1..=3 {
            assert_eq!(
                std::fs::read(root.join(format!("{frame}.exr"))).expect("frame"),
                valid
            );
        }
        std::fs::remove_dir_all(root).expect("remove fixtures");
    }

    #[test]
    fn write_resume_skips_only_nonempty_files_without_pulling() {
        let root = std::env::temp_dir().join(format!("tanova-resume-{}", std::process::id()));
        std::fs::create_dir_all(&root).expect("fixture directory");
        std::fs::write(root.join("1.exr"), resume_exr_fixture()).expect("completed file");
        std::fs::write(root.join("2.exr"), b"").expect("empty file");
        let resolver_root = root.clone();
        let resolver = FramePathResolver(Arc::new(move |_, time| {
            resolver_root.join(format!("{time}.exr"))
        }));
        let (exporter, exports) = probe_exporter();
        let (kernel, evaluations, _release) = write_probe(None, Some(resolver), exporter);
        start_write(&kernel, 3, 1, true);
        assert!(matches!(
            write_event(&kernel),
            KernelEvent::WriteStarted {
                total_frames: 3,
                ..
            }
        ));
        assert!(matches!(write_event(&kernel), KernelEvent::WriteProgress {
            frame: 1, completed_frames: 1, skipped: true, frame_ms: 0.0, path, ..
        } if path == root.join("1.exr")));
        assert!(matches!(
            write_event(&kernel),
            KernelEvent::WriteFrameRendered { frame: 1, .. }
        ));
        for frame in [2, 3] {
            assert!(matches!(write_event(&kernel), KernelEvent::WriteProgress {
                frame: actual, skipped: false, ..
            } if actual == i64::from(frame)));
            assert!(
                matches!(write_event(&kernel), KernelEvent::WriteFrameRendered {
                frame: actual, ..
            } if actual == frame)
            );
        }
        assert!(matches!(
            write_event(&kernel),
            KernelEvent::WriteCompleted {
                frames_written: 2,
                ..
            }
        ));
        assert_eq!(evaluations.try_iter().collect::<Vec<_>>(), [2, 3]);
        assert_eq!(exports.try_iter().collect::<Vec<_>>(), [2, 3]);
        kernel.shutdown();
        std::fs::remove_dir_all(root).expect("remove fixture");
    }

    #[test]
    fn shutdown_interrupts_active_write_without_exporting_remaining_frames() {
        let (exporter, exports) = probe_exporter();
        let (kernel, evaluations, release) = write_probe(Some(1), None, exporter);
        start_write(&kernel, 10, 1, false);
        assert_eq!(
            evaluations
                .recv_timeout(Duration::from_secs(5))
                .expect("pull"),
            1
        );
        let events = kernel.events().clone();
        let cancelled = Arc::clone(&kernel.write_cancel.flag);
        let shutdown = thread::spawn(move || kernel.shutdown());
        let deadline = Instant::now() + Duration::from_secs(5);
        while !cancelled.load(Ordering::SeqCst) {
            assert!(
                Instant::now() < deadline,
                "shutdown did not signal cancellation"
            );
            thread::yield_now();
        }
        release.send(()).expect("unblock pull");
        shutdown.join().expect("shutdown worker");
        let remaining: Vec<_> = events.try_iter().collect();
        assert!(remaining.iter().any(|event| matches!(
            event,
            KernelEvent::WriteCancelled {
                frames_written: 0,
                ..
            }
        )));
        assert!(
            !remaining
                .iter()
                .any(|event| matches!(event, KernelEvent::WriteCompleted { .. }))
        );
        assert!(exports.is_empty());
        assert!(evaluations.is_empty());
    }

    #[test]
    fn save_as_rebases_media_paths_before_export_and_notifies_the_ui() {
        let root = std::env::temp_dir().join(format!("tanova-save-rebase-{}", std::process::id()));
        let old = root.join("original");
        let new = root.join("relocated");
        let absolute = root.join("absolute.exr").to_string_lossy().into_owned();
        let fixtures = [
            (
                NodeId(1),
                "Read",
                "plates/shot.%04d.exr",
                "../original/plates/shot.%04d.exr",
            ),
            (
                NodeId(2),
                "Write",
                "output/shot.####.exr",
                "../original/output/shot.####.exr",
            ),
            (
                NodeId(3),
                "CubeLUT",
                "./look/../grade.cube",
                "../original/grade.cube",
            ),
            (NodeId(4), "Read", absolute.as_str(), absolute.as_str()),
        ];
        let kernel = KernelHandle::spawn().expect("kernel");
        let mut dag = Dag::new();
        for (id, kind, input, _) in fixtures {
            dag.add_node(id, kind).expect("media node");
            dag.set_knob(id, "file", KnobValue::Text(input.into()))
                .expect("path knob");
        }
        kernel
            .send(KernelMessage::ReplaceDag {
                dag: Box::new(dag),
                viewer_target: None,
            })
            .expect("graph");
        kernel
            .send(KernelMessage::SetProjectDir(Some(old.clone())))
            .expect("project");
        let blocker = root.join("file_parent");
        std::fs::create_dir_all(&root).expect("fixture directory");
        std::fs::write(&blocker, "regular file").expect("block the save directory");
        kernel
            .send(KernelMessage::SaveScript {
                path: blocker.join("project.tnv"),
            })
            .expect("failed Save As requested");
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let event = kernel
                .events()
                .recv_deadline(deadline)
                .expect("save failure");
            assert!(!matches!(event, KernelEvent::MediaPathsRebased(_)));
            if matches!(event, KernelEvent::ScriptError { .. }) {
                break;
            }
        }
        let path = new.join("project.tnv");
        kernel
            .send(KernelMessage::SaveScript { path: path.clone() })
            .expect("Save As");
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut paths = Vec::new();
        loop {
            match kernel.events().recv_deadline(deadline).expect("save event") {
                KernelEvent::MediaPathsRebased(changes) => paths = changes,
                KernelEvent::ScriptSaved { path: saved } if saved == path => break,
                KernelEvent::ScriptError { message } => panic!("{message}"),
                _ => {}
            }
        }
        assert_eq!(
            paths,
            fixtures[..3]
                .iter()
                .map(|(id, _, _, expected)| (*id, (*expected).to_string()))
                .collect::<Vec<_>>()
        );
        let saved = std::fs::read_to_string(&path).expect("project TCL");
        for (_, _, _, value) in fixtures {
            let escaped = value.replace('\\', "\\\\");
            assert!(saved.contains(&format!(" file \"{escaped}\"")), "{saved}");
        }
        kernel
            .send(KernelMessage::SaveScript { path: path.clone() })
            .expect("save in place");
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let event = kernel
                .events()
                .recv_deadline(deadline)
                .expect("same-directory save");
            assert!(!matches!(event, KernelEvent::MediaPathsRebased(_)));
            if matches!(event, KernelEvent::ScriptSaved { .. }) {
                break;
            }
        }
        assert_eq!(std::fs::read_to_string(&path).expect("project TCL"), saved);
        kernel.shutdown();
        std::fs::remove_dir_all(root).expect("cleanup");
    }

    #[test]
    fn set_project_directory_invalidates_cached_viewer_and_skips_identical_updates() {
        struct ProjectProbe;
        impl crate::types::NodeTrait for ProjectProbe {
            fn evaluate(&self, ctx: &EvalContext, _: &[Packet]) -> Result<Packet, NodeError> {
                let mut packet = Packet::new();
                packet.insert(ctx.project_dir().map(std::path::Path::to_path_buf));
                Ok(packet)
            }

            fn serialize_to_tcl(&self) -> String {
                "ProjectProbe {}".into()
            }
        }

        let kernel = KernelHandle::spawn().expect("kernel");
        let mut dag = Dag::new();
        dag.add_node_with_implementation(WRITE_PROBE, "ProjectProbe", Arc::new(ProjectProbe))
            .expect("probe");
        let mut ctx = EvalContext::new();
        let governor = MemoryGovernor::new(1024);
        let epoch = RenderEpoch::new();
        dag.evaluate_pull(WRITE_PROBE, &ctx, &governor, &epoch, epoch.current())
            .expect("cached pull");
        assert!(!dag.cache_mut().is_empty());
        let (events, event_rx) = unbounded();
        let mut dirty = false;
        set_project_dir(
            Some("show/a".into()),
            &mut ctx,
            &mut dag,
            &epoch,
            &events,
            &mut dirty,
        );
        assert!(dag.cache_mut().is_empty());
        assert!(dirty);
        assert!(matches!(
            event_rx.try_recv(),
            Ok(KernelEvent::EpochChanged(1))
        ));
        kernel
            .send(KernelMessage::ReplaceDag {
                dag: Box::new(dag),
                viewer_target: Some(WRITE_PROBE),
            })
            .expect("graph");
        let receive = || {
            kernel
                .frames()
                .recv_timeout(Duration::from_secs(5))
                .expect("viewer frame")
        };
        assert_eq!(receive().packet.get::<Option<PathBuf>>(), Some(&None));
        for dir in [
            Some(PathBuf::from("show/a")),
            Some(PathBuf::from("show/b")),
            None,
        ] {
            kernel
                .send(KernelMessage::SetProjectDir(dir.clone()))
                .expect("directory");
            assert_eq!(receive().packet.get::<Option<PathBuf>>(), Some(&dir));
        }
        kernel
            .send(KernelMessage::SetProjectDir(None))
            .expect("same directory");
        assert!(matches!(
            kernel.frames().recv_timeout(Duration::from_millis(100)),
            Err(crossbeam_channel::RecvTimeoutError::Timeout)
        ));
        kernel.shutdown();
    }

    #[test]
    fn preview_knob_curve_updates_dag_without_creating_undo_entry() {
        let kernel = KernelHandle::spawn().expect("kernel");
        let node = NodeId(1);
        let mut dag = Dag::new();
        dag.add_node(node, "KnobEcho").expect("probe");
        let curve = |value| {
            let mut curve = AnimationCurve::new();
            curve.set_key(1.0, value, crate::InterpMode::Linear);
            vec![curve]
        };
        let original = curve(2.0);
        dag.apply_command(UndoableCommand::SetKnobCurve {
            node,
            name: "value".into(),
            curves: original.clone(),
            previous: vec![],
        })
        .expect("initial curve");
        kernel.send(KernelMessage::SetTime(1.0)).expect("time");
        kernel
            .send(KernelMessage::ReplaceDag {
                dag: Box::new(dag),
                viewer_target: Some(node),
            })
            .expect("graph");
        let frame = || {
            *kernel
                .frames()
                .recv_timeout(Duration::from_secs(5))
                .expect("frame")
                .packet
                .get::<u32>()
                .expect("value")
        };
        assert_eq!(frame(), 2);
        kernel
            .send(KernelMessage::PreviewKnobCurve {
                node,
                name: "value".into(),
                curves: curve(9.0),
            })
            .expect("preview");
        assert_eq!(frame(), 9);
        kernel.send(KernelMessage::Undo).expect("empty undo");
        kernel.send(KernelMessage::RequestRender).expect("barrier");
        assert_eq!(frame(), 9);
        kernel
            .send(KernelMessage::Execute(UndoableCommand::SetKnobCurve {
                node,
                name: "value".into(),
                curves: curve(9.0),
                previous: original,
            }))
            .expect("commit");
        assert_eq!(frame(), 9);
        kernel.send(KernelMessage::Undo).expect("undo gesture");
        assert_eq!(frame(), 2);
        kernel.shutdown();
    }

    #[test]
    fn preview_knob_updates_dag_without_creating_undo_entry() {
        let kernel = KernelHandle::spawn().expect("kernel");
        let node = NodeId(1);
        let mut dag = Dag::new();
        dag.add_node(node, "KnobEcho").expect("probe");
        dag.apply_command(UndoableCommand::SetKnob {
            node,
            knob: "value".into(),
            value: KnobValue::Float(2.0),
            previous: KnobValue::Float(0.0),
        })
        .expect("initial knob");
        kernel.send(KernelMessage::SetTime(1.0)).expect("time");
        kernel
            .send(KernelMessage::ReplaceDag {
                dag: Box::new(dag),
                viewer_target: Some(node),
            })
            .expect("graph");
        let frame = || {
            *kernel
                .frames()
                .recv_timeout(Duration::from_secs(5))
                .expect("frame")
                .packet
                .get::<u32>()
                .expect("value")
        };
        assert_eq!(frame(), 2);
        kernel
            .send(KernelMessage::PreviewKnob {
                node,
                knob: "value".into(),
                value: KnobValue::Float(9.0),
            })
            .expect("preview");
        assert_eq!(frame(), 9);
        kernel.send(KernelMessage::Undo).expect("empty undo");
        kernel.send(KernelMessage::RequestRender).expect("barrier");
        assert_eq!(frame(), 9);
        kernel
            .send(KernelMessage::Execute(UndoableCommand::SetKnob {
                node,
                knob: "value".into(),
                value: KnobValue::Float(9.0),
                previous: KnobValue::Float(2.0),
            }))
            .expect("commit");
        assert_eq!(frame(), 9);
        kernel.send(KernelMessage::Undo).expect("undo gesture");
        assert_eq!(frame(), 2);
        kernel.shutdown();
    }

    #[test]
    fn secondary_viewer_evaluates_independently_and_shares_primary_packet_when_same_node() {
        struct Probe(Arc<std::sync::atomic::AtomicUsize>);
        impl crate::NodeTrait for Probe {
            fn evaluate(&self, ctx: &EvalContext, _: &[Packet]) -> Result<Packet, NodeError> {
                self.0.fetch_add(1, Ordering::SeqCst);
                let mut packet = Packet::new();
                packet.insert((ctx.proxy_scale(), ctx.viewport_roi()));
                Ok(packet)
            }
            fn serialize_to_tcl(&self) -> String {
                String::new()
            }
        }
        let kernel = KernelHandle::spawn().expect("kernel");
        let primary_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let secondary_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut dag = Dag::new();
        for (id, kind, calls) in [
            (1, "PrimaryProbe", &primary_calls),
            (2, "SecondaryProbe", &secondary_calls),
        ] {
            dag.add_node_with_implementation(NodeId(id), kind, Arc::new(Probe(Arc::clone(calls))))
                .expect("probe node");
        }
        kernel
            .send(KernelMessage::ReplaceDag {
                dag: Box::new(dag),
                viewer_target: Some(NodeId(1)),
            })
            .expect("graph");
        let timeout = Duration::from_secs(5);
        let primary = kernel.frames().recv_timeout(timeout).expect("primary");
        let secondary = || {
            kernel
                .secondary_frames()
                .recv_timeout(timeout)
                .expect("secondary")
        };

        kernel
            .send(KernelMessage::SetSecondaryViewerNode(None))
            .expect("disabled");
        assert!(secondary().is_cleared());
        assert_eq!(primary_calls.load(Ordering::SeqCst), 1);
        assert_eq!(secondary_calls.load(Ordering::SeqCst), 0);

        kernel
            .send(KernelMessage::SetSecondaryViewerNode(Some(NodeId(1))))
            .expect("share");
        assert!(Arc::ptr_eq(&primary.packet, &secondary().packet));
        assert_eq!(primary_calls.load(Ordering::SeqCst), 1);

        kernel
            .send(KernelMessage::SetSecondaryViewerNode(Some(NodeId(2))))
            .expect("independent");
        assert_eq!(secondary().node, Some(NodeId(2)));
        kernel
            .send(KernelMessage::SetSecondaryViewerProxy(0.5))
            .expect("proxy");
        assert_eq!(secondary().proxy_scale, 0.5);
        let roi = ViewportRoi {
            min_x: 0,
            min_y: 0,
            max_x: 256,
            max_y: 256,
            format_height: 512,
        };
        kernel
            .send(KernelMessage::SetSecondaryViewerRoi(Some(roi)))
            .expect("ROI");
        let frame = secondary();
        assert_eq!(
            frame.packet.get::<(f32, Option<ViewportRoi>)>(),
            Some(&(0.5, Some(roi)))
        );
        assert_eq!(
            primary.packet.get::<(f32, Option<ViewportRoi>)>(),
            Some(&(1.0, None))
        );
        assert_eq!(primary_calls.load(Ordering::SeqCst), 1);
        assert_eq!(secondary_calls.load(Ordering::SeqCst), 3);
        assert!(kernel.frames().is_empty());
        kernel.shutdown();
    }

    #[test]
    fn playback_budget_eviction_updates_published_frame_numbers() {
        struct TestFrame;

        impl crate::NodeTrait for TestFrame {
            fn evaluate(&self, ctx: &EvalContext, _inputs: &[Packet]) -> Result<Packet, NodeError> {
                let mut packet = Packet::new().with_estimated_bytes(12 * 1024 * 1024);
                packet.insert(ctx.time().unwrap_or_default());
                Ok(packet)
            }

            fn serialize_to_tcl(&self) -> String {
                String::new()
            }
        }

        let kernel = KernelHandle::spawn_with_governor(MemoryGovernor::new(64 * 1024 * 1024))
            .expect("kernel");
        let node = NodeId(1);
        let mut dag = Dag::new();
        dag.add_node_with_implementation(node, "TestFrame", Arc::new(TestFrame))
            .expect("test node");
        kernel
            .send(KernelMessage::SetTime(1.0))
            .expect("initial time");
        kernel
            .send(KernelMessage::ReplaceDag {
                dag: Box::new(dag),
                viewer_target: Some(node),
            })
            .expect("install graph");

        let receive = || {
            kernel
                .frames()
                .recv_timeout(Duration::from_secs(5))
                .expect("frame")
                .packet
        };
        assert_eq!(receive().get::<f64>(), Some(&1.0));
        for time in [2.0, 1.0, 3.0] {
            kernel
                .send(KernelMessage::SetTime(time))
                .expect("request frame");
            assert_eq!(receive().get::<f64>(), Some(&time));
        }
        let updates: Vec<_> = kernel
            .events()
            .try_iter()
            .filter_map(|event| match event {
                KernelEvent::PlaybackCacheUpdated(frames) => Some(frames),
                _ => None,
            })
            .collect();
        assert!(updates.contains(&vec![1, 2]));
        assert_eq!(updates.last(), Some(&vec![1, 3]));
        kernel.shutdown();
    }

    #[test]
    fn playback_reuses_viewer_packets_and_invalidates_on_edit_and_purge() {
        let kernel = KernelHandle::spawn().expect("kernel");
        let node = NodeId(1);
        let mut dag = Dag::new();
        dag.add_node_with_implementation(node, "KnobEcho", knob_echo_factory())
            .expect("probe");
        kernel.send(KernelMessage::SetTime(1.0)).expect("time");
        kernel
            .send(KernelMessage::ReplaceDag {
                dag: Box::new(dag),
                viewer_target: Some(node),
            })
            .expect("graph");
        let receive = || {
            kernel
                .frames()
                .recv_timeout(Duration::from_secs(5))
                .expect("frame")
                .packet
        };
        let first = receive();
        for frame in [2.0, 3.0] {
            kernel.send(KernelMessage::SetTime(frame)).expect("time");
            receive();
        }
        assert!(kernel.events().try_iter().any(
            |event| matches!(event, KernelEvent::PlaybackCacheUpdated(frames) if frames == [1,2,3])
        ));
        kernel.send(KernelMessage::SetTime(1.0)).expect("revisit");
        assert!(Arc::ptr_eq(&first, &receive()));
        assert!(
            !kernel
                .events()
                .try_iter()
                .any(|event| matches!(event, KernelEvent::PerfSnapshot(_)))
        );

        kernel
            .send(KernelMessage::Execute(UndoableCommand::SetKnob {
                node,
                knob: "value".into(),
                value: KnobValue::Float(7.0),
                previous: KnobValue::Float(0.0),
            }))
            .expect("edit");
        assert_eq!(receive().get::<u32>(), Some(&7));
        assert!(kernel.events().try_iter().any(
            |event| matches!(event, KernelEvent::PlaybackCacheUpdated(frames) if frames.is_empty())
        ));
        kernel.events().try_iter().for_each(drop);
        kernel.send(KernelMessage::PurgeCache).expect("purge");
        loop {
            let event = kernel
                .events()
                .recv_timeout(Duration::from_secs(5))
                .expect("purge event");
            if let KernelEvent::PlaybackCacheUpdated(frames) = event {
                assert!(frames.is_empty());
                break;
            }
        }
        kernel.shutdown();
    }

    #[test]
    fn write_snapshot_excludes_roi_and_leaves_viewer_roi_intact() {
        struct RoiProbe;
        impl crate::NodeTrait for RoiProbe {
            fn evaluate(&self, ctx: &EvalContext, _: &[Packet]) -> Result<Packet, NodeError> {
                let mut packet = Packet::new();
                packet.insert(ctx.viewport_roi());
                Ok(packet)
            }

            fn serialize_to_tcl(&self) -> String {
                "Write {}".into()
            }
        }
        let kernel = KernelHandle::spawn().expect("kernel");
        let mut dag = Dag::new();
        dag.add_node_with_implementation(WRITE_PROBE, "Write", Arc::new(RoiProbe))
            .expect("probe");
        let roi = ViewportRoi {
            min_x: 256,
            min_y: 256,
            max_x: 512,
            max_y: 512,
            format_height: 512,
        };
        let mut context = EvalContext::new();
        context.insert(ContextFrameExporter(Arc::new(|packet, _, ctx, _| {
            if ctx.viewport_roi().is_some() || packet.get::<Option<ViewportRoi>>() != Some(&None) {
                return Err(NodeError::Other("export received Viewer ROI".into()));
            }
            Ok("frame.exr".into())
        })));
        kernel
            .send(KernelMessage::SetBaseContext(context))
            .expect("context");
        kernel
            .send(KernelMessage::ReplaceDag {
                dag: Box::new(dag),
                viewer_target: Some(WRITE_PROBE),
            })
            .expect("graph");
        let receive = || {
            kernel
                .frames()
                .recv_timeout(Duration::from_secs(5))
                .expect("frame")
                .packet
        };
        receive();
        kernel
            .send(KernelMessage::SetViewportRoi(Some(roi)))
            .expect("ROI");
        assert_eq!(receive().get::<Option<ViewportRoi>>(), Some(&Some(roi)));
        kernel
            .send(KernelMessage::ExecuteWriteNode { node: WRITE_PROBE })
            .expect("export");
        assert_eq!(receive().get::<Option<ViewportRoi>>(), Some(&Some(roi)));
        assert!(
            kernel
                .events()
                .try_iter()
                .any(|event| matches!(event, KernelEvent::WriteCompleted { .. }))
        );
        kernel.shutdown();
    }

    #[test]
    fn context_write_callbacks_take_precedence_and_receive_project_directory() {
        let kernel = KernelHandle::spawn().expect("kernel");
        let (evaluated, evaluations) = unbounded();
        let (_release, resume) = unbounded();
        let mut dag = Dag::new();
        dag.add_node_with_implementation(
            WRITE_PROBE,
            "Write",
            Arc::new(WriteProbe {
                evaluated,
                blocked_frame: None,
                release: resume,
            }),
        )
        .expect("probe");
        let mut ctx = EvalContext::new();
        ctx.insert(FrameExporter(Arc::new(|_, _, _| {
            panic!("legacy exporter invoked")
        })));
        ctx.insert(FramePathResolver(Arc::new(|_, _| {
            panic!("legacy resolver invoked")
        })));
        let (callbacks, observed) = unbounded();
        let resolver_callbacks = callbacks.clone();
        ctx.insert(ContextFramePathResolver(Arc::new(move |_, ctx, time| {
            resolver_callbacks
                .send((
                    "resolver",
                    ctx.project_dir().map(std::path::Path::to_path_buf),
                    ctx.time(),
                    time,
                ))
                .expect("resolver observer");
            PathBuf::new()
        })));
        ctx.insert(ContextFrameExporter(Arc::new(move |_, _, ctx, time| {
            callbacks
                .send((
                    "exporter",
                    ctx.project_dir().map(std::path::Path::to_path_buf),
                    ctx.time(),
                    time,
                ))
                .expect("exporter observer");
            Ok("frame.exr".into())
        })));
        kernel
            .send(KernelMessage::SetBaseContext(ctx))
            .expect("context");
        kernel
            .send(KernelMessage::SetProjectDir(Some("show/project".into())))
            .expect("project");
        kernel
            .send(KernelMessage::ReplaceDag {
                dag: Box::new(dag),
                viewer_target: None,
            })
            .expect("graph");
        start_write(&kernel, 1, 1, true);
        for name in ["resolver", "exporter"] {
            assert_eq!(
                observed
                    .recv_timeout(Duration::from_secs(5))
                    .expect("callback"),
                (name, Some("show/project".into()), Some(1.0), 1.0)
            );
        }
        assert_eq!(evaluations.try_iter().collect::<Vec<_>>(), [1]);
        kernel.shutdown();
    }

    #[test]
    fn authoritative_autosave_path_upgrades_v1_request_for_schema_2_without_clobbering() {
        let dir = std::env::temp_dir().join(format!("tanova_auth_autosave_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let v1_req = dir.join("autosave.tnv");
        let v1_tcl = "version 15.0 v5
# tanova_schema 1
";
        let v2_tcl = "version 15.0 v5
# tanova_schema 2
# tanova_features grade_channels
";

        // Schema-1 payload keeps autosave.tnv.
        assert_eq!(authoritative_autosave_path(v1_req.clone(), v1_tcl), v1_req);

        // Schema-2 payload upgrades autosave.tnv -> autosave_v2.tnv when unoccupied.
        let expected_v2 = dir.join("autosave_v2.tnv");
        assert_eq!(
            authoritative_autosave_path(v1_req.clone(), v2_tcl),
            expected_v2
        );

        // When an unowned autosave_v2.tnv already exists, isolate into a PID-scoped v2 slot.
        std::fs::write(&expected_v2, v2_tcl).unwrap();
        let isolated = authoritative_autosave_path(v1_req.clone(), v2_tcl);
        assert_ne!(isolated, v1_req);
        assert_ne!(isolated, expected_v2);
        let isolated_name = isolated.file_name().and_then(|n| n.to_str()).unwrap();
        assert!(isolated_name.starts_with("autosave_v2_") && isolated_name.ends_with(".tnv"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn duplicate_connect_edge_noop_is_excluded_from_undo_and_curve_batch_keeps_boundary() {
        let mut dag = Dag::new();
        dag.add_node(NodeId(1), "Constant").unwrap();
        dag.add_node(NodeId(2), "Grade").unwrap();
        let mut undo = UndoStack::new();
        let (tx, _rx) = crossbeam_channel::unbounded();

        let connect = UndoableCommand::ConnectEdge {
            from_node: NodeId(1),
            from_port: PortId(0),
            to_node: NodeId(2),
            to_port: PortId(0),
        };
        assert_eq!(
            apply_and_record(&mut dag, &mut undo, &tx, connect.clone()),
            Some(true)
        );
        // Re-connecting the exact same edge is a no-op and must not add a second undo entry.
        assert_eq!(
            apply_and_record(&mut dag, &mut undo, &tx, connect),
            Some(false)
        );
        assert!(undo.undo().is_some());
        assert!(
            undo.undo().is_none(),
            "duplicate connect must not create extra undo entry"
        );

        // Isolated Batch([SetKnobCurve]) commits must not coalesce across gestures.
        let mut c1 = AnimationCurve::new();
        c1.set_key(1.0, 0.0, crate::InterpMode::Smooth);
        let mut c2 = c1.clone();
        c2.set_key(1.0, 0.5, crate::InterpMode::Smooth);
        let b1 = vec![UndoableCommand::SetKnobCurve {
            node: NodeId(2),
            name: "mix".into(),
            curves: vec![c1.clone()],
            previous: Vec::new(),
        }];
        let b2 = vec![UndoableCommand::SetKnobCurve {
            node: NodeId(2),
            name: "mix".into(),
            curves: vec![c2],
            previous: vec![c1],
        }];
        assert!(!batches_share_knob_session(&b1, &b2));
    }

    #[test]
    fn graph_revision_advances_on_pixel_changing_edits_only() {
        use crate::knobs::KnobValue;
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");

        kernel
            .send(KernelMessage::SetBaseContext(EvalContext::new()))
            .expect("base context");
        kernel
            .send(KernelMessage::Execute(UndoableCommand::AddNode {
                id: NodeId(1),
                kind: "Constant".to_string(),
                x: 0.0,
                y: 0.0,
            }))
            .expect("add node");
        kernel
            .send(KernelMessage::SetViewerNode(Some(NodeId(1))))
            .expect("set viewer");

        // AddNode is pixel-changing, so graph_revision is already 1.
        let frame = kernel
            .frames()
            .recv_timeout(Duration::from_secs(5))
            .expect("viewer should render automatically");
        assert_eq!(frame.graph_revision, 1);

        // A layout-only MoveNode does not trigger a render, so no frame is
        // emitted. It must also not advance graph_revision; we verify this
        // indirectly: after a subsequent pixel-changing edit, graph_revision
        // must be exactly 2 (not 3).
        kernel
            .send(KernelMessage::Execute(UndoableCommand::MoveNode {
                id: NodeId(1),
                from_x: 0.0,
                from_y: 0.0,
                to_x: 10.0,
                to_y: 10.0,
            }))
            .expect("move node");

        // A pixel-changing PreviewKnob advances graph_revision by exactly 1.
        kernel
            .send(KernelMessage::PreviewKnob {
                node: NodeId(1),
                knob: "color".into(),
                value: KnobValue::Color([1.0, 0.0, 0.0, 1.0]),
            })
            .expect("set knob");
        let frame = kernel
            .frames()
            .recv_timeout(Duration::from_secs(5))
            .expect("viewer should render after knob change");
        assert_eq!(
            frame.graph_revision, 2,
            "layout-only move must not add an extra graph_revision increment"
        );

        kernel.shutdown();
    }

    fn constant_tracker_setup(kernel: &KernelHandle, tracker: NodeId) {
        kernel
            .send(KernelMessage::Execute(UndoableCommand::AddNode {
                id: NodeId(1),
                kind: "Constant".to_string(),
                x: 0.0,
                y: 0.0,
            }))
            .expect("add source");
        kernel
            .send(KernelMessage::Execute(UndoableCommand::AddNode {
                id: tracker,
                kind: "Tracker".to_string(),
                x: 0.0,
                y: 0.0,
            }))
            .expect("add tracker");
        kernel
            .send(KernelMessage::Execute(UndoableCommand::ConnectEdge {
                from_node: NodeId(1),
                from_port: PortId(0),
                to_node: tracker,
                to_port: PortId(0),
            }))
            .expect("wire tracker");
    }

    fn tracker_kernel(tracker: PatchTrackerFn) -> KernelHandle {
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let context = EvalContext::new().with_patch_tracker(tracker);
        kernel
            .send(KernelMessage::SetBaseContext(context))
            .expect("set base context");
        kernel
    }

    fn fixed_position_tracker() -> PatchTrackerFn {
        Arc::new(|_reference, _target, spec| {
            Ok(TrackPatchJobMatch {
                position: [100.0 + spec.frame as f32, 200.0 + spec.frame as f32 * 2.0],
                confidence: 0.9,
                low_confidence: false,
            })
        })
    }

    fn slow_position_tracker(delay_ms: u64) -> PatchTrackerFn {
        Arc::new(move |_reference, _target, spec| {
            thread::sleep(Duration::from_millis(delay_ms));
            Ok(TrackPatchJobMatch {
                position: [100.0 + spec.frame as f32, 200.0 + spec.frame as f32 * 2.0],
                confidence: 0.9,
                low_confidence: false,
            })
        })
    }

    fn collect_until_track_terminal(kernel: &KernelHandle) -> Vec<KernelEvent> {
        let mut collected = Vec::new();
        loop {
            let event = kernel
                .events()
                .recv_timeout(Duration::from_secs(10))
                .expect("tracking job should emit a terminal event");
            let terminal = matches!(
                event,
                KernelEvent::TrackCompleted { .. }
                    | KernelEvent::TrackCancelled { .. }
                    | KernelEvent::TrackFailed { .. }
            );
            collected.push(event);
            if terminal {
                return collected;
            }
        }
    }

    fn apply_track_start(
        kernel: &KernelHandle,
        tracker: NodeId,
        direction: TrackDirection,
        start: i64,
        end: i64,
    ) {
        kernel
            .start_track(tracker, direction, start, end, 1.0)
            .expect("start track");
    }

    #[test]
    fn kernel_track_forward_commits_five_frames_as_one_undo_batch() {
        let kernel = tracker_kernel(fixed_position_tracker());
        let tracker = NodeId(2);
        constant_tracker_setup(&kernel, tracker);
        apply_track_start(&kernel, tracker, TrackDirection::Forward, 1, 5);

        let events = collect_until_track_terminal(&kernel);
        let mut progress_frames = Vec::new();
        let mut started_total = None;
        let mut completed_frames = None;
        let mut applied_batch = None;
        let applied_before_completed = {
            let applied_pos = events
                .iter()
                .position(|event| matches!(event, KernelEvent::Applied(UndoableCommand::Batch(_))));
            let completed_pos = events
                .iter()
                .position(|event| matches!(event, KernelEvent::TrackCompleted { .. }));
            applied_pos.zip(completed_pos).is_some_and(|(a, c)| a < c)
        };
        for event in &events {
            match event {
                KernelEvent::TrackStarted { total_frames, .. } => {
                    started_total = Some(*total_frames)
                }
                KernelEvent::TrackProgress { frame, .. } => progress_frames.push(*frame),
                KernelEvent::TrackCompleted { frames_tracked, .. } => {
                    completed_frames = Some(*frames_tracked)
                }
                KernelEvent::Applied(UndoableCommand::Batch(commands)) => {
                    // Tracking commits are wrapped in Batch([Batch(...)]) to
                    // prevent undo coalescing; flatten one level to inspect
                    // the inner commands.
                    let mut flat: Vec<UndoableCommand> = Vec::new();
                    for cmd in commands {
                        match cmd {
                            UndoableCommand::Batch(inner) => {
                                flat.extend(inner.iter().cloned());
                            }
                            other => flat.push(other.clone()),
                        }
                    }
                    applied_batch = Some(flat);
                }
                _ => {}
            }
        }
        assert_eq!(started_total, Some(5));
        assert_eq!(progress_frames, vec![1, 2, 3, 4, 5]);
        assert_eq!(completed_frames, Some(5));
        assert!(
            applied_before_completed,
            "commit must precede TrackCompleted"
        );
        let commands = applied_batch.expect("single Batch commit");
        let curves = commands
            .iter()
            .find_map(|command| match command {
                UndoableCommand::SetKnobCurve { name, curves, .. } if name == "track1" => {
                    Some(curves.clone())
                }
                _ => None,
            })
            .expect("track1 curve command");
        assert_eq!(curves.len(), 4);
        let keys_x = &curves[0].keys;
        let keys_y = &curves[1].keys;
        assert_eq!(keys_x.len(), 5);
        assert_eq!(keys_y.len(), 5);
        for (index, frame) in (1..=5).enumerate() {
            assert_eq!(keys_x[index].frame, frame as f64);
            assert!((keys_x[index].value - (100.0 + frame as f64)).abs() < 1e-4);
            assert_eq!(keys_y[index].frame, frame as f64);
            assert!((keys_y[index].value - (200.0 + frame as f64 * 2.0)).abs() < 1e-4);
            assert!(matches!(keys_x[index].interp, InterpMode::Linear));
        }
        assert!(
            commands.iter().any(|command| matches!(
                command,
                UndoableCommand::SetKnob { knob, value: KnobValue::Float(v), .. }
                    if knob == "track1_confidence" && (*v - 0.9).abs() < 1e-6
            )),
            "confidence knob must be committed in the same batch"
        );

        kernel.send(KernelMessage::Undo).expect("undo");
        let mut undone_batch = false;
        for _ in 0..20 {
            match kernel.events().recv_timeout(Duration::from_secs(2)) {
                Ok(KernelEvent::Undone(UndoableCommand::Batch(_))) => {
                    undone_batch = true;
                    break;
                }
                Ok(_) => {}
                Err(_) => break,
            }
        }
        assert!(undone_batch, "tracking commit must undo in one step");
        kernel.shutdown();
    }

    #[test]
    fn kernel_track_step_forward_and_backward_track_exactly_one_frame() {
        let kernel = tracker_kernel(fixed_position_tracker());
        let tracker = NodeId(2);
        constant_tracker_setup(&kernel, tracker);

        apply_track_start(&kernel, tracker, TrackDirection::StepForward, 5, 5);
        let forward = collect_until_track_terminal(&kernel);
        let forward_frames: Vec<i64> = forward
            .iter()
            .filter_map(|event| match event {
                KernelEvent::TrackProgress { frame, .. } => Some(*frame),
                _ => None,
            })
            .collect();
        assert_eq!(forward_frames, vec![6]);
        assert!(forward.iter().any(|event| matches!(
            event,
            KernelEvent::TrackCompleted {
                frames_tracked: 1,
                ..
            }
        )));

        apply_track_start(&kernel, tracker, TrackDirection::StepBackward, 5, 5);
        let backward = collect_until_track_terminal(&kernel);
        let backward_frames: Vec<i64> = backward
            .iter()
            .filter_map(|event| match event {
                KernelEvent::TrackProgress { frame, .. } => Some(*frame),
                _ => None,
            })
            .collect();
        assert_eq!(backward_frames, vec![4]);
        assert!(backward.iter().any(|event| matches!(
            event,
            KernelEvent::TrackCompleted {
                frames_tracked: 1,
                ..
            }
        )));
        kernel.shutdown();
    }

    #[test]
    fn kernel_track_empty_range_completes_with_zero_frames() {
        let kernel = tracker_kernel(fixed_position_tracker());
        let tracker = NodeId(2);
        constant_tracker_setup(&kernel, tracker);
        apply_track_start(&kernel, tracker, TrackDirection::Forward, 5, 4);
        let events = collect_until_track_terminal(&kernel);
        assert!(events.iter().any(|event| matches!(
            event,
            KernelEvent::TrackCompleted {
                frames_tracked: 0,
                ..
            }
        )));
        let started_pos = events
            .iter()
            .position(|event| matches!(event, KernelEvent::TrackStarted { .. }))
            .expect("TrackStarted event");
        assert!(
            !events[started_pos..]
                .iter()
                .any(|event| matches!(event, KernelEvent::Applied(_))),
            "empty track range must not commit an undo command"
        );
        kernel.shutdown();
    }

    #[test]
    fn kernel_track_cancel_commits_tracked_prefix_atomically() {
        let kernel = tracker_kernel(slow_position_tracker(25));
        let tracker = NodeId(2);
        constant_tracker_setup(&kernel, tracker);
        apply_track_start(&kernel, tracker, TrackDirection::Forward, 1, 8);

        let mut events = Vec::new();
        let mut cancel_sent = false;
        loop {
            let event = kernel
                .events()
                .recv_timeout(Duration::from_secs(10))
                .expect("cancel should finish the job");
            let first_progress = matches!(event, KernelEvent::TrackProgress { .. });
            events.push(event);
            if first_progress && !cancel_sent {
                kernel.cancel_track();
                cancel_sent = true;
            }
            if matches!(
                events.last(),
                Some(
                    KernelEvent::TrackCancelled { .. }
                        | KernelEvent::TrackCompleted { .. }
                        | KernelEvent::TrackFailed { .. }
                )
            ) {
                break;
            }
        }
        let cancelled = events.iter().find_map(|event| match event {
            KernelEvent::TrackCancelled { frames_tracked, .. } => Some(*frames_tracked),
            _ => None,
        });
        let cancelled = cancelled.expect("TrackCancelled event");
        assert!(
            (1..8).contains(&cancelled),
            "partial prefix expected, got {cancelled}"
        );
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, KernelEvent::TrackCompleted { .. })),
            "cancelled job must not report completion"
        );
        let batch = events.iter().find_map(|event| match event {
            KernelEvent::Applied(UndoableCommand::Batch(commands)) => {
                // Tracking commits are wrapped in Batch([Batch(...)]) to
                // prevent undo coalescing; flatten one level.
                let mut flat: Vec<UndoableCommand> = Vec::new();
                for cmd in commands {
                    match cmd {
                        UndoableCommand::Batch(inner) => {
                            flat.extend(inner.iter().cloned());
                        }
                        other => flat.push(other.clone()),
                    }
                }
                Some(flat)
            }
            _ => None,
        });
        let commands = batch.expect("cancel prefix must commit one batch");
        let curve_key_count = commands
            .iter()
            .find_map(|command| match command {
                UndoableCommand::SetKnobCurve { name, curves, .. } if name == "track1" => {
                    Some(curves[0].keys.len())
                }
                _ => None,
            })
            .expect("track1 curve");
        assert_eq!(curve_key_count, cancelled);

        kernel.send(KernelMessage::Undo).expect("undo");
        let mut undone = false;
        for _ in 0..20 {
            match kernel.events().recv_timeout(Duration::from_secs(2)) {
                Ok(KernelEvent::Undone(UndoableCommand::Batch(_))) => {
                    undone = true;
                    break;
                }
                Ok(_) => {}
                Err(_) => break,
            }
        }
        assert!(undone);
        kernel.shutdown();
    }

    #[test]
    fn kernel_track_validation_rejects_unwired_zero_tracks_and_overlap() {
        let kernel = tracker_kernel(slow_position_tracker(20));
        let unwired = NodeId(4);
        kernel
            .send(KernelMessage::Execute(UndoableCommand::AddNode {
                id: unwired,
                kind: "Tracker".to_string(),
                x: 0.0,
                y: 0.0,
            }))
            .expect("add unwired tracker");
        apply_track_start(&kernel, unwired, TrackDirection::Forward, 1, 2);
        let events = collect_until_track_terminal(&kernel);
        assert!(events.iter().any(|event| matches!(
            event,
            KernelEvent::TrackFailed { node, frames_tracked: 0, .. } if *node == unwired
        )));

        let tracker = NodeId(2);
        constant_tracker_setup(&kernel, tracker);
        kernel
            .send(KernelMessage::Execute(UndoableCommand::SetKnob {
                node: tracker,
                knob: "track1_enable".to_string(),
                value: KnobValue::Bool(false),
                previous: KnobValue::Bool(true),
            }))
            .expect("disable track1");
        apply_track_start(&kernel, tracker, TrackDirection::Forward, 1, 2);
        let events = collect_until_track_terminal(&kernel);
        assert!(events.iter().any(|event| matches!(
            event,
            KernelEvent::TrackFailed { node, message, .. }
                if *node == tracker && message.contains("no enabled tracks")
        )));

        kernel
            .send(KernelMessage::Execute(UndoableCommand::SetKnob {
                node: tracker,
                knob: "track1_enable".to_string(),
                value: KnobValue::Bool(true),
                previous: KnobValue::Bool(false),
            }))
            .expect("enable track1");
        apply_track_start(&kernel, tracker, TrackDirection::Forward, 1, 6);
        // Wait for the job to start, then overlap another start request.
        let mut overlap_checked = false;
        for _ in 0..100 {
            match kernel.events().recv_timeout(Duration::from_secs(2)) {
                Ok(KernelEvent::TrackStarted { .. }) => {
                    kernel
                        .start_track(tracker, TrackDirection::Forward, 1, 6, 1.0)
                        .expect("overlapping start");
                    overlap_checked = true;
                    break;
                }
                Ok(_) => {}
                Err(_) => break,
            }
        }
        assert!(overlap_checked, "first job should start");
        let mut saw_overlap_failure = false;
        let mut finished_first = false;
        while !(saw_overlap_failure && finished_first) {
            let event = kernel
                .events()
                .recv_timeout(Duration::from_secs(10))
                .expect("overlap rejection and first job terminal");
            match event {
                KernelEvent::TrackFailed { message, .. }
                    if message.contains("already in progress") =>
                {
                    saw_overlap_failure = true;
                }
                KernelEvent::TrackCompleted { .. } | KernelEvent::TrackCancelled { .. } => {
                    finished_first = true;
                }
                _ => {}
            }
        }
        kernel.shutdown();
    }

    #[test]
    fn kernel_track_new_script_aborts_job_without_stale_commit() {
        let kernel = tracker_kernel(slow_position_tracker(25));
        let tracker = NodeId(2);
        constant_tracker_setup(&kernel, tracker);
        apply_track_start(&kernel, tracker, TrackDirection::Forward, 1, 8);

        // Wait until at least one frame is tracked, then reset the script.
        let mut tracked_before_reset = false;
        loop {
            let event = kernel
                .events()
                .recv_timeout(Duration::from_secs(10))
                .expect("job should abort on NewScript");
            match event {
                KernelEvent::TrackProgress { .. } if !tracked_before_reset => {
                    tracked_before_reset = true;
                    kernel.send(KernelMessage::NewScript).expect("new script");
                }
                KernelEvent::TrackCancelled { .. } => break,
                KernelEvent::TrackCompleted { .. } => {
                    panic!("NewScript must abort tracking, not complete it")
                }
                _ => {}
            }
        }
        assert!(tracked_before_reset);
        // After NewScript clears the graph the old tracker no longer exists.
        apply_track_start(&kernel, tracker, TrackDirection::Forward, 1, 2);
        let events = collect_until_track_terminal(&kernel);
        assert!(
            events
                .iter()
                .any(|event| matches!(event, KernelEvent::TrackFailed { .. }))
        );
        kernel.shutdown();
    }
}
