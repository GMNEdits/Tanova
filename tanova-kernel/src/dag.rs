//! DAG topology, operation hashing, RAM cache, and lazy-pull evaluation.
//!
//! Nothing is rendered until a viewer asks for a node. Pulling that node
//! recursively pulls its inputs, hashes the whole upstream chain, and consults
//! the cache before any cartridge runs.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fmt;
use std::ops::{Deref, DerefMut};
use std::sync::Arc;
use std::time::Instant;

use indexmap::IndexMap;

use crate::bus::{NodeId, NodePerfSample, PortId, UndoableCommand};
use crate::command::{EdgeSnapshot, GroupMetadata, GroupSource, NodeSnapshot};
use crate::expr::{TclEvalEnv, eval_tcl_expr, expand_tcl_string};
use crate::governor::{MemoryGovernor, RenderEpoch, evaluate_with_airbag};
use crate::knobs::{KnobTable, KnobValue, canonical_f64};
use crate::registry::find_cartridge;
use crate::types::{AnimationCurve, EvalContext, NodeError, NodeTrait, Packet, ProjectFormat};

/// Schema version stamped into every script Tanova exports.
///
/// Line 1 stays Nuke's own `version 15.0 v5` header so external Nuke keeps
/// loading our files; line 2 is a TCL comment (`#`) carrying Tanova's schema,
/// which Nuke ignores and Tanova uses to migrate or reject incompatible files.
///
/// `TANOVA_LEGACY_SCHEMA_VERSION` is the version understood by older binaries
/// (byte-identical export when no new features are in use). `TANOVA_SCHEMA_VERSION`
/// is the maximum schema version this binary writes and accepts on read.
pub const TANOVA_LEGACY_SCHEMA_VERSION: u32 = 1;
pub const TANOVA_SCHEMA_VERSION: u32 = 2;

/// A project feature that requires a newer `.tnv` schema to serialize.
///
/// Sorted so feature tokens are emitted in deterministic order. Extensible
/// for future milestones (e.g. `Tracker`, `RotoPaint`, `Ocio`, `Groups`) without
/// breaking the format structure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ProjectFeature {
    GradeChannels,
    WeightedBezier,
    RotoPaint,
}

impl ProjectFeature {
    /// Returns the lowercase feature token written in `# tanova_features`.
    pub fn as_token(self) -> &'static str {
        match self {
            ProjectFeature::GradeChannels => "grade_channels",
            ProjectFeature::WeightedBezier => "weighted_bezier",
            ProjectFeature::RotoPaint => "roto_paint",
        }
    }

    /// Parses a feature token, returning `None` for unknown future features.
    pub fn from_token(token: &str) -> Option<Self> {
        match token {
            "grade_channels" => Some(ProjectFeature::GradeChannels),
            "weighted_bezier" => Some(ProjectFeature::WeightedBezier),
            "roto_paint" => Some(ProjectFeature::RotoPaint),
            _ => None,
        }
    }
}

/// Static cartridge default width for source nodes (`Constant`).
///
/// Duplicated from `tanova-nodes` because the kernel cannot depend on the
/// cartridge crate; a node's knob at this value means "still untouched".
const DEFAULT_FORMAT_WIDTH: i64 = 1920;

/// Static cartridge default height for source nodes (`Constant`).
const DEFAULT_FORMAT_HEIGHT: i64 = 1080;

/// Project-wide settings persisted in a Nuke `Root { ... }` block.
///
/// These are the knobs an artist edits once per script — resolution, frame
/// range, and playback rate — rather than per-node parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProjectSettings {
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// First frame of the project's playback range.
    pub first_frame: i64,
    /// Last frame of the project's playback range.
    pub last_frame: i64,
    /// Playback rate in frames per second.
    pub fps: f64,
}

impl ProjectSettings {
    /// Builds sanitized project settings.
    ///
    /// Dimensions are clamped to `1..=8192`, the frame range is ordered so
    /// `last_frame >= first_frame`, and `fps` falls back to `24.0` when it is
    /// non-finite or non-positive and is clamped to `1.0..=240.0` otherwise.
    pub fn new(width: u32, height: u32, first_frame: i64, last_frame: i64, fps: f64) -> Self {
        let fps = if fps.is_finite() && fps > 0.0 {
            fps.clamp(1.0, 240.0)
        } else {
            24.0
        };
        Self {
            width: width.clamp(1, 8192),
            height: height.clamp(1, 8192),
            first_frame,
            last_frame: last_frame.max(first_frame),
            fps,
        }
    }

    /// Projects these settings to a [`ProjectFormat`].
    pub fn format(&self) -> ProjectFormat {
        ProjectFormat::new(self.width, self.height)
    }
}

/// A directed connection from an upstream output to a downstream input.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Edge {
    /// Upstream node producing the data.
    pub from_node: NodeId,
    /// Output port on the upstream node.
    pub from_port: PortId,
    /// Downstream node consuming the data.
    pub to_node: NodeId,
    /// Input port on the downstream node.
    pub to_port: PortId,
}

impl Edge {
    /// Builds an edge.
    pub fn new(from_node: NodeId, from_port: PortId, to_node: NodeId, to_port: PortId) -> Self {
        Self {
            from_node,
            from_port,
            to_node,
            to_port,
        }
    }
}

/// Fallback cartridge for node kinds the registry does not know.
///
/// Proprietary Foundry nodes (and any other unregistered class) must not break
/// a script: they pass their `B` input (`PortId(0)`) straight through so the
/// rest of the graph still renders.
#[derive(Debug, Clone, Copy, Default)]
pub struct PassthroughNode;

impl NodeTrait for PassthroughNode {
    fn evaluate(&self, _ctx: &EvalContext, inputs: &[Packet]) -> Result<Packet, NodeError> {
        Ok(inputs.first().cloned().unwrap_or_default())
    }

    fn serialize_to_tcl(&self) -> String {
        "Passthrough {}".to_string()
    }
}

/// One node in the DAG, plus the live state the kernel tracks for it.
pub struct DagNode {
    /// Stable identity of this node.
    pub id: NodeId,
    /// Registered cartridge name (e.g. `Blur`).
    pub kind: String,
    /// User-facing parameters.
    pub knobs: KnobTable,
    /// Per-knob animation curves, one curve per channel.
    ///
    /// `BTreeMap` keeps iteration deterministic so `export_to_tcl` and the
    /// operation hash are stable across runs and platforms.
    pub curves: BTreeMap<String, Vec<AnimationCurve>>,
    /// Per-knob live expression source text, keyed by knob name.
    pub expressions: BTreeMap<String, String>,
    /// Linked clone source. When set, this node inherits its root's knobs,
    /// curves, and expressions while keeping its own name, position, bypass
    /// flag, and input edges.
    pub clone_source: Option<NodeId>,
    /// The cartridge itself; `None` until a registry resolves `kind`.
    pub implementation: Option<Arc<dyn NodeTrait>>,
    /// Last panic message, if evaluation crashed this node.
    pub crashed: Option<String>,
    /// Canvas-space X position of the node.
    pub x: f32,
    /// Canvas-space Y position of the node.
    pub y: f32,
    /// Bypass flag: a disabled node passes its `B` input straight through and
    /// never runs its cartridge.
    pub disabled: bool,
    /// A registered node added before the project format was known can still
    /// inherit its untouched extent from an evaluation context.
    inherits_unset_extent: bool,
    /// Opaque inner TCL of a `Group` block, preserved verbatim so `.nk`
    /// gizmos survive a Tanova round trip without being flattened.
    pub raw_group_body: Option<String>,
    /// Declared Group arity, including disconnected input ports.
    pub group_input_count: usize,
}

impl DagNode {
    /// Creates a node without an attached cartridge.
    pub fn new(id: NodeId, kind: impl Into<String>) -> Self {
        Self {
            id,
            kind: kind.into(),
            knobs: KnobTable::new(),
            curves: BTreeMap::new(),
            expressions: BTreeMap::new(),
            clone_source: None,
            implementation: None,
            crashed: None,
            x: 0.0,
            y: 0.0,
            disabled: false,
            inherits_unset_extent: false,
            raw_group_body: None,
            group_input_count: 0,
        }
    }

    /// Attaches a cartridge implementation.
    pub fn with_implementation(mut self, implementation: Arc<dyn NodeTrait>) -> Self {
        self.implementation = Some(implementation);
        self
    }

    /// Returns the knob table with every animated knob evaluated at `frame`.
    ///
    /// Static knobs are copied verbatim. Float knobs read channel 0, Int knobs
    /// round channel 0, and Color knobs evaluate each channel from its own
    /// curve (falling back to channel 0, then to the static base value).
    /// Knobs with no non-empty curve stay exactly as stored.
    pub fn evaluated_knobs_at(&self, frame: f64) -> KnobTable {
        let mut knobs = self.knobs.clone();
        for (name, channel_curves) in &self.curves {
            if channel_curves.is_empty() || channel_curves.iter().all(|curve| curve.is_empty()) {
                continue;
            }
            let Some(base) = self.knobs.get(name) else {
                continue;
            };
            let evaluated = match base {
                KnobValue::Float(_) => KnobValue::Float(channel_curves[0].evaluate(frame)),
                KnobValue::Int(_) => {
                    KnobValue::Int(channel_curves[0].evaluate(frame).round() as i64)
                }
                KnobValue::Color(base) => {
                    let mut channels = *base;
                    for (index, channel) in channels.iter_mut().enumerate() {
                        let curve = channel_curves
                            .get(index)
                            .filter(|curve| !curve.is_empty())
                            .or_else(|| channel_curves.first().filter(|curve| !curve.is_empty()));
                        if let Some(curve) = curve {
                            *channel = curve.evaluate(frame) as f32;
                        }
                    }
                    KnobValue::Color(channels)
                }
                _ => continue,
            };
            knobs.insert(name.clone(), evaluated);
        }
        knobs
    }
}

impl fmt::Debug for DagNode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DagNode")
            .field("id", &self.id)
            .field("kind", &self.kind)
            .field("knobs", &self.knobs)
            .field("curves", &self.curves)
            .field("expressions", &self.expressions)
            .field("clone_source", &self.clone_source)
            .field("has_implementation", &self.implementation.is_some())
            .field("crashed", &self.crashed)
            .field("x", &self.x)
            .field("y", &self.y)
            .field("disabled", &self.disabled)
            .finish()
    }
}

/// Content hash of a node's fully resolved operation.
///
/// Two pulls with the same op hash are guaranteed to produce the same packet,
/// which is what makes cache hits safe.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OpHash([u8; 32]);

impl OpHash {
    /// Raw hash bytes.
    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Lowercase hexadecimal representation, handy for logs.
    pub fn to_hex(&self) -> String {
        use std::fmt::Write as _;

        let mut text = String::with_capacity(64);
        for byte in self.0 {
            let _ = write!(text, "{byte:02x}");
        }
        text
    }
}

impl fmt::Debug for OpHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("OpHash").field(&self.to_hex()).finish()
    }
}

impl fmt::Display for OpHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

impl From<blake3::Hash> for OpHash {
    fn from(hash: blake3::Hash) -> Self {
        Self(*hash.as_bytes())
    }
}

/// One cache entry for the bounded GreedyDual-Size packet cache.
///
/// `priority` orders entries for eviction: the lowest-priority entry is the
/// victim when the cache is full. A cache hit refreshes `priority` to the
/// entry's cost-per-KiB value, so actively scrubbed nodes stay hot, while
/// expensive-but-compact entries (high `cost_us` per KiB) are inherently
/// harder to evict than large-cheap ones.
#[derive(Debug, Clone)]
pub struct CacheEntry {
    /// Node that produced the packet.
    ///
    /// A node evaluated at several frames (a `TimeOffset` branch) owns one
    /// entry per frame, so invalidation must be able to find them all by node
    /// even though `node_hashes` only remembers the most recent hash.
    pub node_id: NodeId,
    /// The cached packet.
    pub packet: Arc<Packet>,
    /// Measured evaluation cost in microseconds (floored at 1).
    pub cost_us: u64,
    /// Estimated heavy-payload bytes of `packet` at admission.
    pub size_bytes: usize,
    /// Cost-per-KiB plus the recency clock at insert or last hit time.
    pub priority: f64,
}

/// GreedyDual-Size priority: recency plus measured cost per estimated KiB.
///
/// `size_bytes` is floored at 1024 so packets with no byte estimate (or tiny
/// control packets) keep the historical cost-only ordering: `size_kib == 1.0`
/// makes the value exactly `global_clock + cost_us`.
fn entry_priority(global_clock: f64, cost_us: u64, size_bytes: usize) -> f64 {
    let size_kib = (size_bytes.max(1024) as f64) / 1024.0;
    global_clock + (cost_us.max(1) as f64) / size_kib
}

/// The kernel's graph: nodes, edges, and the packet cache.
#[derive(Debug)]
pub struct Dag {
    nodes: IndexMap<NodeId, DagNode>,
    edges: Vec<Edge>,
    cache: HashMap<OpHash, CacheEntry>,
    /// Most recent op hash per node, used for targeted cache invalidation.
    node_hashes: HashMap<NodeId, OpHash>,
    /// Active project format, stamped onto source cartridges when they spawn.
    project_format: Option<ProjectFormat>,
    /// Project-wide settings persisted in `Root { ... }`.
    project_settings: Option<ProjectSettings>,
    /// Maximum number of cached packets (0 disables caching entirely).
    pub max_cache_entries: usize,
    /// Maximum estimated bytes of cached packets (0 disables caching).
    max_cache_bytes: usize,
    /// Sum of `CacheEntry::size_bytes` currently held in `cache`.
    cached_bytes: usize,
    /// Monotonic recency clock, advanced to evicted priorities on eviction.
    pub global_clock: f64,
    /// Per-node timing samples from the last `evaluate_pull` traversal.
    perf_samples: Vec<NodePerfSample>,
    /// Frame requested by the most recent pull (defaults to frame 1.0).
    ///
    /// Used to keep a knob's static fallback synced with its animation when a
    /// curve is edited, without threading an extra parameter through
    /// [`Dag::apply_command`].
    current_frame: f64,
}

/// Mutable view of the packet cache that re-syncs the byte total on drop.
///
/// Some callers replace or clear the whole map through [`Dag::cache_mut`]
/// (e.g. render-trigger invalidation and command rollback). Recomputing
/// `cached_bytes` when the view goes away keeps the accounting exact without
/// changing those call sites.
pub struct CacheMut<'a> {
    dag: &'a mut Dag,
}

impl Deref for CacheMut<'_> {
    type Target = HashMap<OpHash, CacheEntry>;

    fn deref(&self) -> &Self::Target {
        &self.dag.cache
    }
}

impl DerefMut for CacheMut<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.dag.cache
    }
}

impl Drop for CacheMut<'_> {
    fn drop(&mut self) {
        self.dag.cached_bytes = self.dag.cache.values().map(|entry| entry.size_bytes).sum();
    }
}

impl Dag {
    /// Default number of cached packets kept by [`Dag::new`].
    pub const DEFAULT_MAX_CACHE_ENTRIES: usize = 64;

    /// Default estimated-byte budget for the mid-graph packet cache (512 MiB).
    pub const DEFAULT_MAX_CACHE_BYTES: usize = 512 * 1024 * 1024;

    /// Creates an empty graph with the default cache capacity.
    pub fn new() -> Self {
        Self::with_cache_capacity(Self::DEFAULT_MAX_CACHE_ENTRIES)
    }

    /// Creates an empty graph with a specific cache capacity.
    ///
    /// A capacity of zero disables caching entirely.
    pub fn with_cache_capacity(capacity: usize) -> Self {
        Self {
            nodes: IndexMap::new(),
            edges: Vec::new(),
            cache: HashMap::new(),
            node_hashes: HashMap::new(),
            project_format: None,
            project_settings: None,
            max_cache_entries: capacity,
            max_cache_bytes: Self::DEFAULT_MAX_CACHE_BYTES,
            cached_bytes: 0,
            global_clock: 0.0,
            perf_samples: Vec::new(),
            current_frame: 1.0,
        }
    }

    /// Records the active project format so newly spawned sources inherit it.
    ///
    /// Mirrors `GraphMirror::set_project_format` on the UI side so the kernel
    /// and the panel agree on a Constant's initial `format_width`/`format_height`.
    pub fn set_project_format(&mut self, format: Option<ProjectFormat>) {
        self.project_format = format;
    }

    /// Returns the active project format, if one is set.
    pub fn project_format(&self) -> Option<ProjectFormat> {
        self.project_format
    }

    /// Returns the frame requested by the most recent evaluation (defaults to
    /// `1.0` before any pull or viewer-time note).
    pub fn current_frame(&self) -> f64 {
        self.current_frame
    }

    /// Sets the frame returned by [`Dag::current_frame`] without evaluating.
    pub fn set_current_frame(&mut self, frame: f64) {
        if frame.is_finite() {
            self.current_frame = frame;
        }
    }

    /// Returns the project-wide settings persisted in `Root { ... }`, if any.
    pub fn project_settings(&self) -> Option<ProjectSettings> {
        self.project_settings
    }

    /// Sets the project-wide settings and mirrors them into `project_format`.
    ///
    /// Keeping the two in sync means newly spawned generators inherit the
    /// resolution from `Root` without a separate UI round-trip.
    pub fn set_project_settings(&mut self, settings: Option<ProjectSettings>) {
        self.project_settings = settings;
        if let Some(settings) = settings {
            self.project_format = Some(settings.format());
        }
    }

    /// Borrows a node.
    pub fn node(&self, id: NodeId) -> Option<&DagNode> {
        self.nodes.get(&id)
    }

    /// Mutably borrows a node.
    pub fn node_mut(&mut self, id: NodeId) -> Option<&mut DagNode> {
        self.nodes.get_mut(&id)
    }

    /// Iterates nodes in insertion order.
    pub fn nodes(&self) -> impl Iterator<Item = &DagNode> + '_ {
        self.nodes.values()
    }

    /// Number of nodes.
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Returns `true` if the graph currently holds `id`.
    pub fn contains_node(&self, id: NodeId) -> bool {
        self.nodes.contains_key(&id)
    }

    /// Next unused node id, used when the kernel has to create a node itself.
    pub fn next_node_id(&self) -> NodeId {
        NodeId(
            self.nodes
                .keys()
                .map(|id| id.0)
                .max()
                .unwrap_or(0)
                .saturating_add(1),
        )
    }

    /// Iterates edges in connection order.
    pub fn edges(&self) -> impl Iterator<Item = &Edge> + '_ {
        self.edges.iter()
    }

    /// Number of edges.
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    /// Borrows the packet cache.
    pub fn cache(&self) -> &HashMap<OpHash, CacheEntry> {
        &self.cache
    }

    /// Mutably borrows the packet cache.
    pub fn cache_mut(&mut self) -> CacheMut<'_> {
        CacheMut { dag: self }
    }

    /// Maximum number of cached packets (0 disables caching entirely).
    pub fn max_cache_entries(&self) -> usize {
        self.max_cache_entries
    }

    /// Sets the maximum number of cached packets.
    ///
    /// A capacity of zero disables caching entirely. Lowering the capacity
    /// below the current entry count does not evict immediately; the next
    /// insertion triggers GreedyDual-Size eviction.
    pub fn set_max_cache_entries(&mut self, max: usize) {
        self.max_cache_entries = max;
    }

    /// Number of packets currently in the cache.
    pub fn cache_len(&self) -> usize {
        self.cache.len()
    }

    /// Estimated-byte budget for cached packets (0 disables caching).
    pub fn max_cache_bytes(&self) -> usize {
        self.max_cache_bytes
    }

    /// Sets the estimated-byte budget and immediately evicts down to it.
    ///
    /// Unlike the entry-count cap, shrinking the byte budget takes effect at
    /// once so a tighter limit never leaves the cache over budget until the
    /// next admission.
    pub fn set_max_cache_bytes(&mut self, bytes: usize) {
        self.max_cache_bytes = bytes;
        while self.cached_bytes > bytes && self.evict_one_lowest_priority() {}
    }

    /// Estimated bytes currently held by cached packets.
    pub fn cached_bytes(&self) -> usize {
        self.cached_bytes
    }

    /// Drains and returns per-node timing samples from the last `evaluate_pull`
    /// traversal. Called by the kernel after each `render_viewer()` frame to
    /// emit a single `KernelEvent::PerfSnapshot`.
    pub fn take_perf_samples(&mut self) -> Vec<NodePerfSample> {
        std::mem::take(&mut self.perf_samples)
    }

    /// Clears the cache and resets the recency clock.
    pub fn clear_cache(&mut self) {
        self.cache.clear();
        self.cached_bytes = 0;
        self.global_clock = 0.0;
    }

    /// Evicts the single lowest-priority cache entry (GreedyDual-Size victim),
    /// advancing `global_clock` to its priority and dropping its `Arc<Packet>`
    /// so any unshared `MemoryPermit`s are released back to the governor.
    ///
    /// Returns `true` if an entry was evicted, `false` if the cache is empty.
    pub fn evict_one_lowest_priority(&mut self) -> bool {
        let Some((victim_hash, victim_priority)) = self
            .cache
            .iter()
            .min_by(|(_, a), (_, b)| a.priority.total_cmp(&b.priority))
            .map(|(hash, entry)| (*hash, entry.priority))
        else {
            return false;
        };
        self.global_clock = victim_priority;
        let removed = self.cache.remove(&victim_hash);
        if let Some(entry) = &removed {
            self.cached_bytes = self.cached_bytes.saturating_sub(entry.size_bytes);
        }
        removed.is_some()
    }

    /// Removes cached packets for `node_id`, every node downstream of it
    /// (reachable via outgoing edges), every clone that inherits from an
    /// affected node, and every expression-bearing node that reads an affected
    /// node. Upstream nodes (e.g. a `Constant` feeding a `Transform`) keep
    /// their cache entries intact, so a knob drag on a downstream node doesn't
    /// force upstream re-allocation.
    pub fn invalidate_downstream(&mut self, node_id: NodeId) {
        let mut affected: HashSet<NodeId> = HashSet::new();
        affected.insert(node_id);
        loop {
            let mut changed = false;
            // Outgoing DAG edges propagate invalidation downstream.
            for edge in &self.edges {
                if affected.contains(&edge.from_node)
                    && edge.to_node != edge.from_node
                    && affected.insert(edge.to_node)
                {
                    changed = true;
                }
            }
            for node in self.nodes.values() {
                if affected.contains(&node.id) {
                    continue;
                }
                // A clone inherits its root's knobs, curves, and expressions.
                if let Some(source) = node.clone_source
                    && (affected.contains(&source)
                        || self
                            .resolve_clone_root(source)
                            .is_ok_and(|root| affected.contains(&root)))
                    && affected.insert(node.id)
                {
                    changed = true;
                    continue;
                }
                // An expression that reads an affected node must re-evaluate.
                if !node.expressions.is_empty()
                    && node.expressions.values().any(|expr| {
                        extract_value_references(expr).into_iter().any(|key| {
                            let Some((node_ref, _)) = key.rsplit_once('.') else {
                                return false;
                            };
                            self.find_node_by_alias(node_ref).is_some_and(|other| {
                                affected.contains(&other)
                                    || self
                                        .resolve_clone_root(other)
                                        .is_ok_and(|root| affected.contains(&root))
                            })
                        })
                    })
                    && affected.insert(node.id)
                {
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        for node in &affected {
            if let Some(hash) = self.node_hashes.get(node)
                && let Some(entry) = self.cache.remove(hash)
            {
                self.cached_bytes = self.cached_bytes.saturating_sub(entry.size_bytes);
            }
        }
        // A node evaluated at several frames has one cache entry per frame but
        // only one slot in `node_hashes`, so also drop every entry by node id.
        // This keeps a `TimeOffset` branch from serving a stale frame after an
        // upstream knob edit.
        let mut removed_bytes = 0usize;
        self.cache.retain(|_, entry| {
            if affected.contains(&entry.node_id) {
                removed_bytes = removed_bytes.saturating_add(entry.size_bytes);
                false
            } else {
                true
            }
        });
        self.cached_bytes = self.cached_bytes.saturating_sub(removed_bytes);
    }

    /// Returns the deterministically sorted, deduplicated set of project
    /// features required to faithfully serialize this graph.
    ///
    /// `GradeChannels` is required when any `Grade` node has a non-default
    /// `channels` knob (anything other than `"rgb"`). `WeightedBezier` is
    /// required when any animated curve contains a keyframe with a custom
    /// Bezier handle weight (`in_weight` or `out_weight`).
    pub fn required_project_features(&self) -> Vec<ProjectFeature> {
        let mut features: Vec<ProjectFeature> = Vec::new();
        for node in self.nodes.values() {
            if node.kind == "Grade" {
                let has_non_default_channels = matches!(
                    node.knobs.get("channels"),
                    Some(KnobValue::Text(channels))
                        if !channels.trim().is_empty()
                            && !channels.trim().eq_ignore_ascii_case("rgb")
                );
                let has_channels_expr = node
                    .expressions
                    .get("channels")
                    .is_some_and(|expr| !expr.trim().is_empty());
                if (has_non_default_channels || has_channels_expr)
                    && !features.contains(&ProjectFeature::GradeChannels)
                {
                    features.push(ProjectFeature::GradeChannels);
                }
            }
            if node.kind == "RotoPaint" && !features.contains(&ProjectFeature::RotoPaint) {
                features.push(ProjectFeature::RotoPaint);
            }
            for curves in node.curves.values() {
                for curve in curves {
                    for key in &curve.keys {
                        if (key.in_weight.is_some() || key.out_weight.is_some())
                            && !features.contains(&ProjectFeature::WeightedBezier)
                        {
                            features.push(ProjectFeature::WeightedBezier);
                        }
                    }
                }
            }
        }
        features.sort();
        features.dedup();
        features
    }

    /// Serializes the whole graph back into Nuke `.nk` stack syntax.
    ///
    /// Nodes are emitted in topological order so every `push $N...` refers to
    /// an upstream node that is already on the stack. Disconnected ports are
    /// written as `push 0`, which the parser reads back as "no input".
    ///
    /// Milestone 49 export contract (1:1 Stage 2 parser parity):
    /// - A numeric (Float/Int/Bool/Color) live expression is emitted as
    ///   ` <knob> {{<expr>}}` inside the node block.
    /// - A text expression is emitted as ` <knob> {{=<expr>}}` (the leading
    ///   `=` marks string expansion).
    /// - A linked clone emits ` tanova_clone $N<source-index>` inside the node
    ///   block, where `<source-index>` is the source node's 1-based variable
    ///   index in export order.
    ///
    /// Scripts without expressions or clone links are byte-identical to the
    /// pre-M49 export.
    pub fn export_to_tcl(&self) -> String {
        use std::fmt::Write as _;

        let order = self.topological_order();
        let mut variables: HashMap<NodeId, usize> = HashMap::with_capacity(order.len());
        for (index, id) in order.iter().enumerate() {
            variables.insert(*id, index + 1);
        }

        let mut out = String::from("version 15.0 v5\n");
        // Tanova's own schema marker. `#` is a TCL comment, so Nuke ignores
        // it while Tanova can version (and safely reject) its own scripts.
        // When no new features are in use we emit schema 1 for 100% byte-
        // identical backward compatibility with older Tanova binaries. When
        // any feature requires schema 2 we emit schema 2 plus a
        // `# tanova_features` manifest so future versions never silently
        // mis-render unknown features.
        let features = self.required_project_features();
        if features.is_empty() {
            out.push_str("# tanova_schema 1\n");
        } else {
            out.push_str(&format!("# tanova_schema {}\n", TANOVA_SCHEMA_VERSION));
            let tokens: Vec<&str> = features
                .iter()
                .copied()
                .map(ProjectFeature::as_token)
                .collect();
            out.push_str(&format!("# tanova_features {}\n", tokens.join(" ")));
        }
        // Emit a standard Nuke `Root { ... }` block for project-wide settings.
        // Only when settings exist and the graph has no explicit `Root` node,
        // so bare `Dag::new()` graphs keep their existing byte-for-byte export.
        if let Some(settings) = self.project_settings
            && !self.nodes.values().any(|node| node.kind == "Root")
        {
            out.push_str("Root {\n");
            out.push_str(" inputs 0\n");
            let _ = writeln!(out, " first_frame {}", settings.first_frame);
            let _ = writeln!(out, " last_frame {}", settings.last_frame);
            let _ = writeln!(out, " fps {}", settings.fps);
            let _ = writeln!(
                out,
                " format \"{} {} 0 0 {} {} 1 Tanova_{}x{}\"",
                settings.width,
                settings.height,
                settings.width,
                settings.height,
                settings.width,
                settings.height
            );
            out.push_str("}\n");
        }
        for id in &order {
            let Some(node) = self.nodes.get(id) else {
                continue;
            };

            let mut incoming: Vec<Edge> = self
                .edges
                .iter()
                .filter(|edge| edge.to_node == *id)
                .copied()
                .collect();
            incoming.sort_by_key(|edge| edge.to_port.0);
            let total_inputs = incoming
                .last()
                .map_or(0, |edge| edge.to_port.0 as usize + 1)
                .max(node.group_input_count);

            // Highest port first: the parser pops the top of the stack for
            // port 0, matching Nuke's reverse push order.
            for port in (0..total_inputs).rev() {
                match incoming.iter().find(|edge| edge.to_port.0 as usize == port) {
                    Some(edge) => {
                        let variable = variables.get(&edge.from_node).copied().unwrap_or(0);
                        let _ = writeln!(out, "push $N{variable}");
                    }
                    None => out.push_str("push 0\n"),
                }
            }

            let _ = writeln!(out, "{} {{", node.kind);
            let _ = writeln!(out, " inputs {total_inputs}");
            // Persist non-zero canvas coordinates as xpos/ypos for
            // round-trip compatibility with .nk loaders. Zero positions are
            // omitted so existing Milestone 10 scripts remain 100%
            // compatible. The "xpos" and "ypos" keys are never stored in
            // node.knobs, so they can never collide with emitted values.
            if node.x.abs() > 1e-4 {
                let _ = writeln!(out, " xpos {}", node.x.round() as i32);
            }
            if node.y.abs() > 1e-4 {
                let _ = writeln!(out, " ypos {}", node.y.round() as i32);
            }
            // Bypass state round-trips as Nuke's own `disable true` line.
            // Omitted when false so existing scripts and export tests are
            // byte-for-byte unchanged.
            if node.disabled {
                out.push_str(" disable true\n");
            }
            if let Some(source) = node.clone_source
                && let Some(variable) = variables.get(&source)
            {
                let _ = writeln!(out, " tanova_clone $N{variable}");
            }
            for (name, value) in node.knobs.iter() {
                // Skip xpos/ypos knobs if present (they are layout data, not
                // user parameters), and never let a stray `disable` knob
                // shadow the real bypass flag.
                if name == "xpos" || name == "ypos" || name == "disable" {
                    continue;
                }
                if let Some(expression) = node.expressions.get(name) {
                    let expression = expression.trim_start_matches('=');
                    let rendered = if matches!(value, KnobValue::Text(_)) {
                        format!("{{{{={expression}}}}}")
                    } else {
                        format!("{{{{{expression}}}}}")
                    };
                    let _ = writeln!(out, " {name} {rendered}");
                    continue;
                }
                if let Some(serialized) = serialize_animated_knob(node.curves.get(name), value) {
                    let _ = writeln!(out, " {name} {serialized}");
                    continue;
                }
                let _ = writeln!(out, " {name} {}", format_knob_value(value));
            }
            out.push_str("}\n");

            // `Group` bodies are opaque TCL in Nuke; replay them verbatim so
            // gizmos round-trip instead of collapsing to an empty passthrough.
            if let Some(body) = node.raw_group_body.as_deref() {
                out.push_str(body);
                if !body.is_empty() && !body.ends_with('\n') {
                    out.push('\n');
                }
                out.push_str("end_group\n");
            }

            if let Some(variable) = variables.get(id) {
                let _ = writeln!(out, "set N{variable} [stack 0]");
            }
        }
        out
    }

    /// Orders nodes so every node appears after all of its inputs.
    fn topological_order(&self) -> Vec<NodeId> {
        let mut indegree: HashMap<NodeId, usize> = self.nodes.keys().map(|id| (*id, 0)).collect();
        for edge in &self.edges {
            if let Some(degree) = indegree.get_mut(&edge.to_node) {
                *degree += 1;
            }
        }
        // Clone links are ordering dependencies too: the source node must be
        // assigned its `$N` variable before the clone can refer to it.
        for node in self.nodes.values() {
            if let Some(source) = node.clone_source
                && source != node.id
                && self.nodes.contains_key(&source)
                && let Some(degree) = indegree.get_mut(&node.id)
            {
                *degree += 1;
            }
        }

        let mut queue: VecDeque<NodeId> = self
            .nodes
            .keys()
            .filter(|id| indegree.get(id).copied().unwrap_or(0) == 0)
            .copied()
            .collect();
        let mut order = Vec::with_capacity(self.nodes.len());

        while let Some(id) = queue.pop_front() {
            order.push(id);
            for edge in self.edges.iter().filter(|edge| edge.from_node == id) {
                if let Some(degree) = indegree.get_mut(&edge.to_node) {
                    *degree = degree.saturating_sub(1);
                    if *degree == 0 {
                        queue.push_back(edge.to_node);
                    }
                }
            }
            for node in self.nodes.values() {
                if node.clone_source == Some(id)
                    && node.id != id
                    && let Some(degree) = indegree.get_mut(&node.id)
                {
                    *degree = degree.saturating_sub(1);
                    if *degree == 0 {
                        queue.push_back(node.id);
                    }
                }
            }
        }

        // A cycle should be impossible; keep the remaining nodes visible rather
        // than silently dropping them.
        if order.len() < self.nodes.len() {
            for id in self.nodes.keys() {
                if !order.contains(id) {
                    order.push(*id);
                }
            }
        }
        order
    }

    /// Adds a node, auto-wiring its cartridge from the registry when the kind
    /// is registered.
    ///
    /// Registered cartridges contribute their default knobs and factory
    /// implementation. Unknown kinds receive a [`PassthroughNode`] so scripts
    /// containing proprietary nodes still evaluate end-to-end.
    pub fn add_node(&mut self, id: NodeId, kind: impl Into<String>) -> Result<(), NodeError> {
        let kind = kind.into();
        let mut node = DagNode::new(id, kind.clone());
        match find_cartridge(&kind) {
            Some(descriptor) => {
                node.knobs = (descriptor.default_knobs)();
                node.implementation = Some((descriptor.factory)());
            }
            None => {
                node.implementation = Some(Arc::new(PassthroughNode));
            }
        }
        if let Some(format) = self.project_format {
            Self::stamp_project_format_defaults(&node.kind, &mut node.knobs, format);
        } else {
            node.inherits_unset_extent = matches!(
                kind.as_str(),
                "Constant"
                    | "CheckerBoard2"
                    | "Ramp"
                    | "Reformat"
                    | "Crop"
                    | "Noise"
                    | "Text"
                    | "Roto"
                    | "RotoPaint"
            );
        }
        self.insert_node(node)
    }

    /// Adds a node and records its canvas position.
    pub fn add_node_at(
        &mut self,
        id: NodeId,
        kind: impl Into<String>,
        x: f32,
        y: f32,
    ) -> Result<(), NodeError> {
        self.add_node(id, kind)?;
        self.set_position(id, x, y)
    }

    /// Moves a node in canvas space.
    pub fn set_position(&mut self, id: NodeId, x: f32, y: f32) -> Result<(), NodeError> {
        let node = self
            .nodes
            .get_mut(&id)
            .ok_or(NodeError::UnknownNode(id.0))?;
        node.x = x;
        node.y = y;
        Ok(())
    }

    /// Bypasses (`true`) or re-enables (`false`) a node.
    ///
    /// A disabled node never runs its cartridge: [`Dag::pull`] hands its `B`
    /// input straight through, exactly like Nuke's `D` hotkey.
    pub fn set_disabled(&mut self, id: NodeId, disabled: bool) -> Result<(), NodeError> {
        let node = self
            .nodes
            .get_mut(&id)
            .ok_or(NodeError::UnknownNode(id.0))?;
        node.disabled = disabled;
        Ok(())
    }

    /// Returns a node's bypass state, or `None` when it does not exist.
    pub fn is_disabled(&self, id: NodeId) -> Option<bool> {
        self.nodes.get(&id).map(|node| node.disabled)
    }

    /// Stores the opaque inner TCL of a `Group` block verbatim.
    pub fn set_raw_group_body(&mut self, id: NodeId, body: String) -> Result<(), NodeError> {
        let node = self
            .nodes
            .get_mut(&id)
            .ok_or(NodeError::UnknownNode(id.0))?;
        node.raw_group_body = Some(body);
        Ok(())
    }

    /// Returns the preserved inner TCL of a `Group` block, if any.
    pub fn raw_group_body(&self, id: NodeId) -> Option<&str> {
        self.nodes
            .get(&id)
            .and_then(|node| node.raw_group_body.as_deref())
    }

    /// Stamps default format and spatial knobs when a node is first added.
    ///
    /// The UI calls this same helper for optimistic `AddNode` updates.
    /// Never call it on already authored knobs, such as on restore or edit.
    pub fn stamp_project_format_defaults(kind: &str, knobs: &mut KnobTable, format: ProjectFormat) {
        Self::stamp_format_extent(kind, knobs, format);
        let w = format.width as f32;
        let h = format.height as f32;
        if kind == "Ramp" && knobs.get("p1") == Some(&KnobValue::Color([256.0, 256.0, 0.0, 0.0])) {
            knobs.insert("p1", KnobValue::Color([w, h, 0.0, 0.0]));
        }
        if kind == "CornerPin2D" {
            for (name, default, stamped) in [
                ("to2", [256.0, 0.0, 0.0, 0.0], [w, 0.0, 0.0, 0.0]),
                ("to3", [256.0, 256.0, 0.0, 0.0], [w, h, 0.0, 0.0]),
                ("to4", [0.0, 256.0, 0.0, 0.0], [0.0, h, 0.0, 0.0]),
            ] {
                if knobs.get(name) == Some(&KnobValue::Color(default)) {
                    knobs.insert(name, KnobValue::Color(stamped));
                }
            }
        }
    }

    fn stamp_format_extent(kind: &str, knobs: &mut KnobTable, format: ProjectFormat) {
        if matches!(
            kind,
            "Constant"
                | "CheckerBoard2"
                | "Ramp"
                | "Reformat"
                | "Roto"
                | "RotoPaint"
                | "Noise"
                | "Text"
        ) && knobs.get("format_width") == Some(&KnobValue::Int(DEFAULT_FORMAT_WIDTH))
            && knobs.get("format_height") == Some(&KnobValue::Int(DEFAULT_FORMAT_HEIGHT))
        {
            knobs.insert("format_width", KnobValue::Int(i64::from(format.width)));
            knobs.insert("format_height", KnobValue::Int(i64::from(format.height)));
        }
        if kind == "Crop"
            && knobs.get("box_min") == Some(&KnobValue::Color([0.0; 4]))
            && knobs.get("box_max") == Some(&KnobValue::Color([1920.0, 1080.0, 0.0, 0.0]))
        {
            knobs.insert(
                "box_max",
                KnobValue::Color([format.width as f32, format.height as f32, 0.0, 0.0]),
            );
        }
    }

    /// Sets or clears one knob's live expression source text.
    ///
    /// Editing a linked clone writes through to its clone root so every linked
    /// node shares the same live expression.
    pub fn set_knob_expression(
        &mut self,
        id: NodeId,
        knob: impl Into<String>,
        expr: Option<String>,
    ) -> Result<(), NodeError> {
        let knob = knob.into();
        let root_id = self
            .resolve_clone_root(id)
            .ok()
            .filter(|root| *root != id && self.nodes.contains_key(root));
        let node = self
            .nodes
            .get_mut(&id)
            .ok_or(NodeError::UnknownNode(id.0))?;
        match &expr {
            Some(expr) => {
                node.expressions.insert(knob.clone(), expr.clone());
            }
            None => {
                node.expressions.remove(&knob);
            }
        }
        if let Some(root_id) = root_id {
            if let Some(root) = self.nodes.get_mut(&root_id) {
                match &expr {
                    Some(expr) => {
                        root.expressions.insert(knob.clone(), expr.clone());
                    }
                    None => {
                        root.expressions.remove(&knob);
                    }
                }
            }
            self.invalidate_downstream(root_id);
        } else {
            self.invalidate_downstream(id);
        }
        Ok(())
    }

    /// Links `id` to a clone source, or clears the link with `None`.
    ///
    /// Rejects missing nodes or sources, self-links, and clone chains that
    /// would close a cycle.
    pub fn set_clone_source(
        &mut self,
        id: NodeId,
        source: Option<NodeId>,
    ) -> Result<(), NodeError> {
        if !self.nodes.contains_key(&id) {
            return Err(NodeError::UnknownNode(id.0));
        }
        if let Some(source) = source {
            if source == id {
                return Err(NodeError::CycleDetected {
                    from: id.0,
                    to: id.0,
                });
            }
            if !self.nodes.contains_key(&source) {
                return Err(NodeError::UnknownNode(source.0));
            }
            let mut current = source;
            let mut visited = HashSet::new();
            loop {
                if !visited.insert(current) {
                    return Err(NodeError::CycleDetected {
                        from: current.0,
                        to: current.0,
                    });
                }
                if current == id {
                    return Err(NodeError::CycleDetected {
                        from: source.0,
                        to: id.0,
                    });
                }
                let Some(node) = self.nodes.get(&current) else {
                    return Err(NodeError::UnknownNode(current.0));
                };
                match node.clone_source {
                    Some(next) => current = next,
                    None => break,
                }
            }
        }
        let node = self
            .nodes
            .get_mut(&id)
            .ok_or(NodeError::UnknownNode(id.0))?;
        node.clone_source = source;
        self.invalidate_downstream(id);
        Ok(())
    }

    /// Follows `clone_source` links to the root node whose state is inherited.
    ///
    /// Returns `UnknownNode` when the node or a link target is missing, and
    /// `CycleDetected` when a corrupted snapshot contains a clone cycle.
    pub fn resolve_clone_root(&self, id: NodeId) -> Result<NodeId, NodeError> {
        if !self.nodes.contains_key(&id) {
            return Err(NodeError::UnknownNode(id.0));
        }
        let mut current = id;
        let mut visited = HashSet::new();
        loop {
            if !visited.insert(current) {
                return Err(NodeError::CycleDetected {
                    from: current.0,
                    to: current.0,
                });
            }
            let node = self
                .nodes
                .get(&current)
                .ok_or(NodeError::UnknownNode(current.0))?;
            match node.clone_source {
                Some(source) => {
                    if source == current {
                        return Err(NodeError::CycleDetected {
                            from: current.0,
                            to: source.0,
                        });
                    }
                    if !self.nodes.contains_key(&source) {
                        return Err(NodeError::UnknownNode(source.0));
                    }
                    current = source;
                }
                None => return Ok(current),
            }
        }
    }

    /// Resolves every knob for `id` at the render state in `ctx`.
    ///
    /// Clone links inherit the root's knobs, curves, and expressions while
    /// preserving the clone's own `name` knob. Expressions evaluate live at the
    /// context frame, may read other nodes through `[value Node.knob]`, and
    /// surface circular references or bad syntax as `InvalidKnob`.
    pub fn resolve_node_knobs(
        &self,
        id: NodeId,
        ctx: &EvalContext,
    ) -> Result<KnobTable, NodeError> {
        let mut visiting = Vec::new();
        self.resolve_node_knobs_inner(id, ctx, &mut visiting)
    }

    fn resolve_node_knobs_inner(
        &self,
        id: NodeId,
        ctx: &EvalContext,
        visiting: &mut Vec<NodeId>,
    ) -> Result<KnobTable, NodeError> {
        let root_id = self.resolve_clone_root(id)?;
        if visiting.contains(&root_id) {
            return Err(NodeError::InvalidKnob {
                knob: String::new(),
                reason: "circular expression reference".to_string(),
            });
        }
        let root_node = self
            .nodes
            .get(&root_id)
            .ok_or(NodeError::UnknownNode(root_id.0))?;
        let clone_node = if id != root_id {
            self.nodes.get(&id)
        } else {
            None
        };
        let target_name = clone_node.and_then(|node| node.knobs.get("name").cloned());
        visiting.push(root_id);
        let result =
            self.resolve_root_knobs(root_id, root_node, clone_node, target_name, ctx, visiting);
        visiting.pop();
        result
    }

    fn resolve_root_knobs(
        &self,
        root_id: NodeId,
        root_node: &DagNode,
        clone_node: Option<&DagNode>,
        target_name: Option<KnobValue>,
        ctx: &EvalContext,
        visiting: &mut Vec<NodeId>,
    ) -> Result<KnobTable, NodeError> {
        let frame = ctx.time().unwrap_or(1.0);
        let mut evaluated = root_node.evaluated_knobs_at(frame);
        // Support callers that supply ProjectFormat only in EvalContext.
        // Explicitly authored extents must never enter this fallback.
        if root_node.inherits_unset_extent
            && !root_node
                .curves
                .keys()
                .any(|name| is_format_extent_knob(name))
            && !root_node
                .expressions
                .keys()
                .any(|name| is_format_extent_knob(name))
            && let Some(format) = ctx.project_format()
        {
            Self::stamp_format_extent(&root_node.kind, &mut evaluated, format);
        }

        // A clone inherits the root's expressions and may override individual
        // knobs with its own live expression source.
        let mut expressions = root_node.expressions.clone();
        if let Some(clone) = clone_node {
            for (knob, expr) in &clone.expressions {
                expressions.insert(knob.clone(), expr.clone());
            }
        }

        if !expressions.is_empty() {
            for knob_name in expressions.keys() {
                if !evaluated.contains_key(knob_name) {
                    return Err(NodeError::InvalidKnob {
                        knob: knob_name.clone(),
                        reason: "expression targets unknown knob".to_string(),
                    });
                }
            }
            let mut env = TclEvalEnv::with_frame(frame);
            for (key, value) in std::env::vars() {
                env.set_env(key, value);
            }
            let mut family_aliases = Vec::new();
            for candidate in self.nodes.values() {
                if candidate.id == root_id || self.resolve_clone_root(candidate.id) == Ok(root_id) {
                    family_aliases.extend(node_aliases(candidate));
                }
            }
            family_aliases.sort();
            family_aliases.dedup();
            for (name, value) in evaluated.iter() {
                if expressions.contains_key(name) {
                    continue;
                }
                if let Some(number) = knob_as_f64(value) {
                    env.set_knob(name, number);
                    for alias in &family_aliases {
                        env.set_knob(format!("{alias}.{name}"), number);
                    }
                }
            }
            let mut pending: BTreeMap<String, String> = expressions;
            while !pending.is_empty() {
                let mut progress = false;
                let names: Vec<String> = pending.keys().cloned().collect();
                for knob_name in names {
                    let Some(expr) = pending.get(&knob_name).cloned() else {
                        continue;
                    };
                    let base_value = evaluated.get(&knob_name).cloned().ok_or_else(|| {
                        NodeError::InvalidKnob {
                            knob: knob_name.clone(),
                            reason: "expression targets unknown knob".to_string(),
                        }
                    })?;
                    let is_text = matches!(base_value, KnobValue::Text(_));
                    let references = extract_value_references(&expr);
                    let bare_references = if is_text {
                        Vec::new()
                    } else {
                        extract_bare_identifiers(&expr)
                    };
                    let blocked = references.iter().any(|key| {
                        if let Some((node_ref, knob_part)) = key.rsplit_once('.') {
                            family_aliases.iter().any(|alias| alias == node_ref)
                                && pending.contains_key(knob_part)
                        } else {
                            pending.contains_key(key)
                        }
                    }) || bare_references
                        .iter()
                        .any(|identifier| pending.contains_key(identifier));
                    if blocked {
                        continue;
                    }

                    for key in &references {
                        let Some((node_ref, knob_part)) = key.rsplit_once('.') else {
                            continue;
                        };
                        let Some(other_id) = self.find_node_by_alias(node_ref) else {
                            return Err(NodeError::InvalidKnob {
                                knob: knob_name.clone(),
                                reason: format!("unknown node `{node_ref}`"),
                            });
                        };
                        let other_root = self.resolve_clone_root(other_id)?;
                        if other_root == root_id {
                            // An alias of this same clone family. Family
                            // aliases are already seeded and updated live.
                            let value =
                                evaluated
                                    .get(knob_part)
                                    .ok_or_else(|| NodeError::InvalidKnob {
                                        knob: knob_name.clone(),
                                        reason: format!(
                                            "node `{node_ref}` has no knob `{knob_part}`"
                                        ),
                                    })?;
                            let number =
                                knob_as_f64(value).ok_or_else(|| NodeError::InvalidKnob {
                                    knob: knob_name.clone(),
                                    reason: format!("knob `{node_ref}.{knob_part}` is not numeric"),
                                })?;
                            env.set_knob(format!("{node_ref}.{knob_part}"), number);
                            continue;
                        }
                        if visiting.contains(&other_root) {
                            return Err(NodeError::InvalidKnob {
                                knob: knob_name.clone(),
                                reason: "circular expression reference".to_string(),
                            });
                        }
                        let other_knobs = self.resolve_node_knobs_inner(other_id, ctx, visiting)?;
                        let other_value =
                            other_knobs
                                .get(knob_part)
                                .ok_or_else(|| NodeError::InvalidKnob {
                                    knob: knob_name.clone(),
                                    reason: format!("node `{node_ref}` has no knob `{knob_part}`"),
                                })?;
                        let number =
                            knob_as_f64(other_value).ok_or_else(|| NodeError::InvalidKnob {
                                knob: knob_name.clone(),
                                reason: format!("knob `{node_ref}.{knob_part}` is not numeric"),
                            })?;
                        env.set_knob(format!("{node_ref}.{knob_part}"), number);
                    }

                    let (new_value, numeric) =
                        evaluate_knob_expression(&base_value, &knob_name, &expr, &env)?;
                    evaluated.insert(knob_name.clone(), new_value);
                    if let Some(number) = numeric {
                        env.set_knob(knob_name.as_str(), number);
                        for alias in &family_aliases {
                            env.set_knob(format!("{alias}.{knob_name}"), number);
                        }
                    }
                    pending.remove(&knob_name);
                    progress = true;
                }
                if !progress {
                    let knob = pending.keys().next().cloned().unwrap_or_default();
                    return Err(NodeError::InvalidKnob {
                        knob,
                        reason: "circular expression reference".to_string(),
                    });
                }
            }
        }

        if clone_node.is_some() {
            if let Some(name) = target_name {
                evaluated.insert("name", name);
            } else {
                evaluated.remove("name");
            }
        }
        Ok(evaluated)
    }

    fn find_node_by_alias(&self, name: &str) -> Option<NodeId> {
        let name = name.trim();
        if let Some(node) = self.nodes.values().find(|node| {
            node.knobs
                .get("name")
                .and_then(|value| match value {
                    KnobValue::Text(text) => Some(text.trim() == name),
                    _ => None,
                })
                .unwrap_or(false)
        }) {
            return Some(node.id);
        }
        self.nodes
            .values()
            .find(|node| node_aliases(node).iter().any(|alias| alias == name))
            .map(|node| node.id)
    }

    /// Adds a node with its cartridge attached.
    pub fn add_node_with_implementation(
        &mut self,
        id: NodeId,
        kind: impl Into<String>,
        implementation: Arc<dyn NodeTrait>,
    ) -> Result<(), NodeError> {
        self.insert_node(DagNode::new(id, kind).with_implementation(implementation))
    }

    /// Inserts a fully built node, rejecting duplicate ids.
    pub fn insert_node(&mut self, node: DagNode) -> Result<(), NodeError> {
        if self.nodes.contains_key(&node.id) {
            return Err(NodeError::NodeAlreadyExists(node.id.0));
        }
        self.nodes.insert(node.id, node);
        Ok(())
    }

    /// Removes a node and every edge touching it.
    pub fn remove_node(&mut self, id: NodeId) -> Option<DagNode> {
        let node = self.nodes.shift_remove(&id)?;
        self.edges
            .retain(|edge| edge.from_node != id && edge.to_node != id);
        Some(node)
    }

    /// Captures everything needed to recreate `id` exactly.
    ///
    /// The snapshot includes the full knob table and every incident edge, so
    /// undoing a removal never loses user edits or wiring.
    pub fn snapshot_node(&self, id: NodeId) -> Option<NodeSnapshot> {
        let node = self.nodes.get(&id)?;
        let edges = self
            .edges
            .iter()
            .filter(|edge| edge.from_node == id || edge.to_node == id)
            .map(|edge| {
                EdgeSnapshot::new(edge.from_node, edge.from_port, edge.to_node, edge.to_port)
            })
            .collect();

        Some(NodeSnapshot {
            id,
            kind: node.kind.clone(),
            x: node.x,
            y: node.y,
            disabled: node.disabled,
            knobs: node.knobs.clone(),
            curves: node.curves.clone(),
            expressions: node.expressions.clone(),
            clone_source: node.clone_source,
            edges,
            group_source: node
                .raw_group_body
                .clone()
                .map(|raw_group_body| GroupSource {
                    raw_group_body,
                    input_count: node.group_input_count,
                }),
        })
    }

    /// Builds the full-state [`UndoableCommand::RemoveNode`] for `id`.
    pub fn removal_command(&self, id: NodeId) -> Option<UndoableCommand> {
        let snapshot = self.snapshot_node(id)?;
        Some(UndoableCommand::RemoveNode {
            id: snapshot.id,
            kind: snapshot.kind,
            x: snapshot.x,
            y: snapshot.y,
            disabled: snapshot.disabled,
            knobs: Box::new(snapshot.knobs),
            edges: snapshot.edges,
            expressions: snapshot.expressions,
            clone_source: snapshot.clone_source,
            group_source: snapshot.group_source,
        })
    }

    /// Replaces a UI-built removal with the live snapshot from this graph.
    ///
    /// Other commands pass through untouched. If the node is already gone the
    /// command is returned as-is so the normal error path reports it.
    pub fn enrich(&self, command: UndoableCommand) -> UndoableCommand {
        match command {
            UndoableCommand::RemoveNode {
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
            } => match self.removal_command(id) {
                Some(enriched) => enriched,
                None => UndoableCommand::RemoveNode {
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
                },
            },
            UndoableCommand::SetKnobExpression {
                node,
                knob,
                expression,
                previous,
            } => {
                let previous = match self.nodes.get(&node) {
                    Some(target) => target.expressions.get(&knob).cloned(),
                    None => previous,
                };
                UndoableCommand::SetKnobExpression {
                    node,
                    knob,
                    expression,
                    previous,
                }
            }
            UndoableCommand::SetCloneSource {
                node,
                source,
                previous,
            } => {
                let previous = match self.nodes.get(&node) {
                    Some(target) => target.clone_source,
                    None => previous,
                };
                UndoableCommand::SetCloneSource {
                    node,
                    source,
                    previous,
                }
            }
            other => other,
        }
    }

    /// Recreates a removed node with its exact knobs, position, and wiring.
    ///
    /// Edges are restored best-effort: when several connected nodes are undone
    /// one at a time, a peer may not exist yet. The edge is present in both
    /// endpoints' snapshots, so the later restore reconnects it.
    #[allow(clippy::too_many_arguments)]
    pub fn restore_node(
        &mut self,
        id: NodeId,
        kind: &str,
        x: f32,
        y: f32,
        disabled: bool,
        knobs: &KnobTable,
        edges: &[EdgeSnapshot],
    ) -> Result<(), NodeError> {
        if self.nodes.contains_key(&id) {
            return Err(NodeError::NodeAlreadyExists(id.0));
        }

        let mut node = DagNode::new(id, kind);
        node.knobs = knobs.clone();
        node.x = x;
        node.y = y;
        node.disabled = disabled;
        node.implementation = Some(match find_cartridge(kind) {
            Some(descriptor) => (descriptor.factory)(),
            None => Arc::new(PassthroughNode) as Arc<dyn NodeTrait>,
        });
        self.insert_node(node)?;

        for edge in edges {
            let _ = self.connect_edge(Edge::new(
                edge.from_node,
                edge.from_port,
                edge.to_node,
                edge.to_port,
            ));
        }

        Ok(())
    }

    /// Attaches or replaces a node's cartridge.
    pub fn set_implementation(
        &mut self,
        id: NodeId,
        implementation: Arc<dyn NodeTrait>,
    ) -> Result<(), NodeError> {
        let node = self
            .nodes
            .get_mut(&id)
            .ok_or(NodeError::UnknownNode(id.0))?;
        node.implementation = Some(implementation);
        Ok(())
    }

    /// Connects `from`'s output to input `port` of `to`.
    ///
    /// Before connecting, a depth-first search walks **upstream** from
    /// `from`. If it reaches `to`, then `to` already feeds `from` and the new
    /// edge would close a loop, so the connection is rejected.
    pub fn connect(&mut self, from: NodeId, to: NodeId, port: PortId) -> Result<(), NodeError> {
        if !self.nodes.contains_key(&from) {
            return Err(NodeError::UnknownNode(from.0));
        }
        if !self.nodes.contains_key(&to) {
            return Err(NodeError::UnknownNode(to.0));
        }
        if self.upstream_contains(from, to) {
            return Err(NodeError::Other("Cyclic connection rejected".to_string()));
        }

        self.connect_edge(Edge::new(from, PortId(0), to, port))
    }

    /// Connects two nodes, rejecting loops and dangling endpoints.
    pub fn connect_edge(&mut self, edge: Edge) -> Result<(), NodeError> {
        if !self.nodes.contains_key(&edge.from_node) {
            return Err(NodeError::UnknownNode(edge.from_node.0));
        }
        if !self.nodes.contains_key(&edge.to_node) {
            return Err(NodeError::UnknownNode(edge.to_node.0));
        }
        if self.edges.contains(&edge) {
            return Ok(());
        }
        if self.would_create_cycle(edge.from_node, edge.to_node) {
            return Err(NodeError::CycleDetected {
                from: edge.from_node.0,
                to: edge.to_node.0,
            });
        }

        self.edges.push(edge);
        Ok(())
    }

    /// Removes one connection, returning whether it existed.
    pub fn disconnect_edge(&mut self, edge: &Edge) -> bool {
        let before = self.edges.len();
        self.edges.retain(|candidate| candidate != edge);
        self.edges.len() != before
    }

    /// Returns `true` if data already flows from `from` to `to`, directly or
    /// through other nodes.
    pub fn would_create_cycle(&self, from: NodeId, to: NodeId) -> bool {
        self.upstream_contains(from, to)
    }

    /// Depth-first search **upwards** from `start`, following each node's
    /// inputs. Returns `true` when `target` is reached (or `start` is
    /// `target`, which would be a self-loop).
    fn upstream_contains(&self, start: NodeId, target: NodeId) -> bool {
        if start == target {
            return true;
        }

        let mut seen = HashSet::new();
        let mut stack = vec![start];

        while let Some(current) = stack.pop() {
            if !seen.insert(current) {
                continue;
            }
            for edge in self.edges.iter().filter(|edge| edge.to_node == current) {
                if edge.from_node == target {
                    return true;
                }
                stack.push(edge.from_node);
            }
        }

        false
    }

    /// Sets one knob on a node.
    ///
    /// Editing a linked clone writes through to its clone root, except for the
    /// clone's own `name` knob, which always stays private to that node.
    pub fn set_knob(
        &mut self,
        id: NodeId,
        name: impl Into<String>,
        value: KnobValue,
    ) -> Result<(), NodeError> {
        let name = name.into();
        let root_id = if name == "name" {
            None
        } else {
            self.resolve_clone_root(id)
                .ok()
                .filter(|root| *root != id && self.nodes.contains_key(root))
        };
        let node = self
            .nodes
            .get_mut(&id)
            .ok_or(NodeError::UnknownNode(id.0))?;
        if is_format_extent_knob(&name) {
            node.inherits_unset_extent = false;
        }
        node.knobs.insert(name.clone(), value.clone());
        if let Some(root_id) = root_id {
            if let Some(root) = self.nodes.get_mut(&root_id) {
                if is_format_extent_knob(&name) {
                    root.inherits_unset_extent = false;
                }
                root.knobs.insert(name, value);
            }
            self.invalidate_downstream(root_id);
        }
        Ok(())
    }

    /// Applies a bus command to the graph.
    ///
    /// Returns the (possibly enriched) command that was applied, so callers
    /// can store it in the undo stack. For [`UndoableCommand::Batch`],
    /// sub-commands are enriched and applied one at a time; if any sub-command
    /// fails, all previously applied sub-commands are rolled back.
    pub fn apply_command(
        &mut self,
        command: UndoableCommand,
    ) -> Result<UndoableCommand, NodeError> {
        match command {
            UndoableCommand::AddNode { id, kind, x, y } => {
                self.add_node_at(id, kind.clone(), x, y)?;
                Ok(UndoableCommand::AddNode { id, kind, x, y })
            }
            UndoableCommand::RemoveNode { id, .. } => {
                self.remove_node(id)
                    .map(|_| ())
                    .ok_or(NodeError::UnknownNode(id.0))?;
                // Reconstruct the command with the same fields for return.
                Ok(command)
            }
            UndoableCommand::RestoreNode {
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
            } => {
                self.restore_node(id, &kind, x, y, disabled, &knobs, &edges)?;
                if let Some(node) = self.node_mut(id) {
                    node.expressions = expressions.clone();
                    node.clone_source = clone_source;
                    if let Some(source) = &group_source {
                        node.raw_group_body = Some(source.raw_group_body.clone());
                        node.group_input_count = source.input_count;
                    }
                }
                self.invalidate_downstream(id);
                Ok(UndoableCommand::RestoreNode {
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
                })
            }
            UndoableCommand::SetGroupMetadata {
                id,
                raw_group_body,
                group_input_count,
            }
            | UndoableCommand::GroupMetadataChanged {
                id,
                current:
                    GroupMetadata {
                        raw_group_body,
                        input_count: group_input_count,
                    },
                ..
            } => {
                let node = self.node_mut(id).ok_or(NodeError::UnknownNode(id.0))?;
                let previous = GroupMetadata {
                    raw_group_body: std::mem::replace(
                        &mut node.raw_group_body,
                        raw_group_body.clone(),
                    ),
                    input_count: std::mem::replace(&mut node.group_input_count, group_input_count),
                };
                self.invalidate_downstream(id);
                Ok(UndoableCommand::GroupMetadataChanged {
                    id,
                    current: GroupMetadata {
                        raw_group_body,
                        input_count: group_input_count,
                    },
                    previous,
                })
            }
            UndoableCommand::ConnectEdge {
                from_node,
                from_port,
                to_node,
                to_port,
            } => {
                self.connect_edge(Edge::new(from_node, from_port, to_node, to_port))?;
                Ok(command)
            }
            UndoableCommand::DisconnectEdge {
                from_node,
                from_port,
                to_node,
                to_port,
            } => {
                let edge = Edge::new(from_node, from_port, to_node, to_port);
                if !self.disconnect_edge(&edge) {
                    return Err(NodeError::Other(format!(
                        "cannot disconnect missing edge {}:{from_port:?} -> {}:{to_port:?}",
                        from_node.0, to_node.0
                    )));
                }
                Ok(command)
            }
            UndoableCommand::SetKnob { .. } => {
                let cmd = command.clone();
                if let UndoableCommand::SetKnob {
                    node,
                    knob,
                    value,
                    previous,
                } = cmd
                {
                    self.set_knob(node, knob.clone(), value.clone())?;
                    // Keep the caller's `previous`. The properties panel
                    // latches the value the artist saw before the edit started
                    // and reports it on every keystroke of that session, so
                    // overwriting it here would split the session's undo into
                    // the intermediate keystrokes (`1.0 -> 0.0 -> 0.5`).
                    Ok(UndoableCommand::SetKnob {
                        node,
                        knob,
                        value,
                        previous,
                    })
                } else {
                    Ok(command)
                }
            }
            UndoableCommand::SetDisabled { node, disabled } => {
                self.set_disabled(node, disabled)?;
                Ok(UndoableCommand::SetDisabled { node, disabled })
            }
            UndoableCommand::SetKnobCurve {
                node,
                name,
                curves,
                previous,
            } => {
                let frame = self.current_frame;
                let root_id = if name == "name" {
                    None
                } else {
                    self.resolve_clone_root(node)
                        .ok()
                        .filter(|root| *root != node && self.nodes.contains_key(root))
                };
                let targets: Vec<NodeId> =
                    root_id.into_iter().chain(std::iter::once(node)).collect();
                for target_id in targets {
                    let target = self
                        .nodes
                        .get_mut(&target_id)
                        .ok_or(NodeError::UnknownNode(target_id.0))?;
                    if curves.is_empty() {
                        target.curves.remove(&name);
                    } else {
                        target.curves.insert(name.clone(), curves.clone());
                        // Keep the static fallback in sync with the frame being
                        // evaluated. Downstream export and knob widgets that read
                        // the base table then agree with the live curve.
                        if target.knobs.contains_key(&name) {
                            let resolved = target.evaluated_knobs_at(frame);
                            if let Some(value) = resolved.get(&name).cloned() {
                                target.knobs.insert(name.clone(), value);
                            }
                        }
                    }
                }
                self.invalidate_downstream(root_id.unwrap_or(node));
                Ok(UndoableCommand::SetKnobCurve {
                    node,
                    name,
                    curves,
                    previous,
                })
            }
            UndoableCommand::SetKnobExpression {
                node,
                knob,
                expression,
                previous: _,
            } => {
                let actual_previous = self
                    .nodes
                    .get(&node)
                    .and_then(|target| target.expressions.get(&knob).cloned());
                self.set_knob_expression(node, knob.clone(), expression.clone())?;
                Ok(UndoableCommand::SetKnobExpression {
                    node,
                    knob,
                    expression,
                    previous: actual_previous,
                })
            }
            UndoableCommand::SetCloneSource {
                node,
                source,
                previous: _,
            } => {
                let actual_previous = self.nodes.get(&node).and_then(|target| target.clone_source);
                self.set_clone_source(node, source)?;
                Ok(UndoableCommand::SetCloneSource {
                    node,
                    source,
                    previous: actual_previous,
                })
            }
            UndoableCommand::MoveNode {
                id,
                from_x: _,
                from_y: _,
                to_x,
                to_y,
            } => {
                self.set_position(id, to_x, to_y)?;
                Ok(command)
            }
            UndoableCommand::Batch(cmds) => {
                let mut applied: Vec<UndoableCommand> = Vec::with_capacity(cmds.len());
                for sub_cmd in cmds {
                    let enriched = self.enrich(sub_cmd);
                    match self.apply_command(enriched) {
                        Ok(applied_cmd) => applied.push(applied_cmd),
                        Err(e) => {
                            // Roll back everything applied so far, in reverse order.
                            for rolled in applied.into_iter().rev() {
                                let _ = self.apply_command(rolled.inverse());
                            }
                            return Err(e);
                        }
                    }
                }
                Ok(UndoableCommand::Batch(applied))
            }
        }
    }

    /// Reverses a bus command.
    pub fn undo_command(&mut self, command: &UndoableCommand) -> Result<(), NodeError> {
        let _ = self.apply_command(command.inverse())?;
        Ok(())
    }

    /// Computes the content hash of `target` and everything it pulls from.
    pub fn compute_op_hash(&self, target: NodeId, ctx: &EvalContext) -> Result<OpHash, NodeError> {
        self.hash_node(target, ctx, &mut HashMap::new(), &mut HashSet::new())
    }

    /// Pulls `target` for one frame, using the cache and preemption signals.
    ///
    /// The cache is consulted before any cartridge runs. Input packets are
    /// pulled in input-port order; a stale epoch aborts with
    /// [`NodeError::Preempted`] at every step.
    ///
    /// Per-node timing samples are recorded internally; retrieve them with
    /// [`Dag::take_perf_samples`] after the pull completes.
    pub fn evaluate_pull(
        &mut self,
        target: NodeId,
        ctx: &EvalContext,
        governor: &MemoryGovernor,
        epoch: &RenderEpoch,
        target_epoch: u64,
    ) -> Result<Arc<Packet>, NodeError> {
        self.evaluate_pull_with_origin(target, ctx, governor, epoch, target_epoch)
            .map_err(|(_, error)| error)
    }

    /// Like [`Dag::evaluate_pull`], but preserves the exact failing origin
    /// [`NodeId`] (e.g. a `Read #4` missing-file error reports `NodeId(4)`,
    /// never the downstream Viewer `NodeId(3)`).
    pub fn evaluate_pull_with_origin(
        &mut self,
        target: NodeId,
        ctx: &EvalContext,
        governor: &MemoryGovernor,
        epoch: &RenderEpoch,
        target_epoch: u64,
    ) -> Result<Arc<Packet>, (NodeId, NodeError)> {
        self.perf_samples.clear();
        self.pull(
            target,
            ctx,
            governor,
            epoch,
            target_epoch,
            &mut HashSet::new(),
        )
    }

    pub(crate) fn note_viewer_time(&mut self, ctx: &EvalContext) {
        if let Some(time) = ctx.time() {
            self.current_frame = time;
        }
    }

    fn pull(
        &mut self,
        id: NodeId,
        ctx: &EvalContext,
        governor: &MemoryGovernor,
        epoch: &RenderEpoch,
        target_epoch: u64,
        visiting: &mut HashSet<NodeId>,
    ) -> Result<Arc<Packet>, (NodeId, NodeError)> {
        if !epoch.is_current(target_epoch) {
            return Err((id, NodeError::Preempted));
        }
        if !self.nodes.contains_key(&id) {
            return Err((id, NodeError::UnknownNode(id.0)));
        }
        // Remember the frame being evaluated so curve edits can keep the
        // static fallback knob synced without an extra parameter.
        self.note_viewer_time(ctx);
        if !visiting.insert(id) {
            return Err((
                id,
                NodeError::CycleDetected {
                    from: id.0,
                    to: id.0,
                },
            ));
        }

        let hash = self.compute_op_hash(id, ctx).map_err(|e| (id, e))?;
        self.node_hashes.insert(id, hash);
        // Cache hit: refresh priority so actively scrubbed nodes stay hot.
        if let Some(entry) = self.cache.get_mut(&hash) {
            entry.priority = entry_priority(self.global_clock, entry.cost_us, entry.size_bytes);
            self.perf_samples.push(NodePerfSample {
                node: id,
                eval_us: entry.cost_us,
                from_cache: true,
            });
            visiting.remove(&id);
            return Ok(entry.packet.clone());
        }

        // A bypassed node is a pure wire: it never runs its cartridge, so it
        // does not even need one attached. `B` (`PortId(0)`) is handed through
        // by Arc clone; an unconnected `B` yields an empty packet.
        let disabled = self.nodes.get(&id).is_some_and(|node| node.disabled);
        let implementation = if disabled {
            None
        } else {
            Some(
                self.nodes
                    .get(&id)
                    .and_then(|node| node.implementation.clone())
                    .ok_or((id, NodeError::NoImplementation(id.0)))?,
            )
        };

        // Pixel allocations will reserve permits from the governor when the
        // render milestone lands; the handle is part of the pull contract.
        let _ = governor;

        let mut edges: Vec<Edge> = self
            .edges
            .iter()
            .filter(|edge| edge.to_node == id)
            .copied()
            .collect();
        edges.sort_by_key(|edge| (edge.to_port, edge.from_node, edge.from_port));

        // The node's own context: live knobs plus the governor. Cartridges use
        // it to decide which ports to pull and with what render state, e.g.
        // `Switch` pulls only the active branch and `TimeOffset` rewrites the
        // frame time for the port it requests.
        let mut node_ctx = ctx.clone();
        let resolved_knobs = self
            .resolve_node_knobs(id, ctx)
            .map_err(|error| (id, error))?;
        node_ctx.insert(resolved_knobs);
        node_ctx.insert(governor.clone());

        let connected_ports: Vec<PortId> = edges.iter().map(|edge| edge.to_port).collect();
        // A bypassed node is a pure wire: it only ever forwards `B`
        // (`PortId(0)`), so pulling any other connected branch would waste
        // work and could even run a panicking cartridge for nothing.
        let requested: Vec<(PortId, EvalContext)> = if disabled {
            connected_ports
                .iter()
                .filter(|port| port.0 == 0)
                .map(|&port| (port, node_ctx.clone()))
                .collect()
        } else {
            match implementation.as_ref() {
                Some(implementation) => implementation.upstream_inputs(&node_ctx, &connected_ports),
                None => connected_ports
                    .iter()
                    .map(|&port| (port, node_ctx.clone()))
                    .collect(),
            }
        };

        // Inputs are indexed by port, not by edge order: Nuke's B/A/mask ports
        // must keep their slots even when a requested port arrives out of order
        // or an intermediate port is skipped. Unpulled slots stay empty.
        let max_port = edges
            .iter()
            .map(|edge| edge.to_port.0)
            .chain(requested.iter().map(|(port, _)| port.0))
            .max();
        let mut inputs = vec![Packet::new(); max_port.map_or(0, |port| port as usize + 1)];
        for (port_id, port_ctx) in &requested {
            let Some(edge) = edges.iter().find(|edge| edge.to_port == *port_id) else {
                continue;
            };
            let packet = self.pull(
                edge.from_node,
                port_ctx,
                governor,
                epoch,
                target_epoch,
                visiting,
            )?;
            if let Some(slot) = inputs.get_mut(port_id.0 as usize) {
                *slot = (*packet).clone();
            }
        }

        // Time the cartridge evaluation so the cache can keep expensive
        // entries alive longer than cheap ones (GreedyDual-Size: evict the
        // least valuable entry, where value ~ cost * recency).
        let start = Instant::now();
        let evaluated = loop {
            let result = if disabled {
                Ok(inputs.first().cloned().unwrap_or_default())
            } else {
                match &implementation {
                    Some(implementation) => {
                        evaluate_with_airbag(implementation.as_ref(), &node_ctx, &inputs)
                    }
                    None => Err(NodeError::NoImplementation(id.0)),
                }
            };
            // Cooperative eviction: if the governor rejected a permit, evict
            // the lowest-priority cached entry to free its MemoryPermit(s),
            // then retry once. If memory is still over cap after evicting
            // everything (e.g. in-flight inputs pin RAM), return the Err.
            match &result {
                Err(NodeError::MemoryExceeded { .. })
                    if governor.max_bytes() < usize::MAX && !self.cache.is_empty() =>
                {
                    let before = governor.allocated_bytes();
                    while governor.allocated_bytes() >= before && !self.cache.is_empty() {
                        self.evict_one_lowest_priority();
                    }
                    if governor.allocated_bytes() < before {
                        continue; // freed RAM — retry evaluation
                    }
                    break result; // still over cap — report the error
                }
                _ => break result,
            }
        };
        let cost_us = start.elapsed().as_micros().max(1) as u64;
        self.perf_samples.push(NodePerfSample {
            node: id,
            eval_us: cost_us,
            from_cache: false,
        });

        if !epoch.is_current(target_epoch) {
            visiting.remove(&id);
            return Err((id, NodeError::Preempted));
        }

        let packet = match evaluated {
            Ok(packet) => {
                if let Some(node) = self.nodes.get_mut(&id) {
                    node.crashed = None;
                }
                Arc::new(packet)
            }
            Err(error) => {
                if let NodeError::Panic(message) = &error {
                    if let Some(node) = self.nodes.get_mut(&id) {
                        node.crashed = Some(message.clone());
                    }
                }
                visiting.remove(&id);
                return Err((id, error));
            }
        };

        // Byte-aware GreedyDual-Size admission. A packet larger than the whole
        // budget is still returned to the caller but never enters the cache,
        // so one giant 8K/multi-layer result cannot flush the useful cache.
        let entry_bytes = packet.estimated_bytes();
        let oversized = self.max_cache_bytes > 0 && entry_bytes > self.max_cache_bytes;
        if self.max_cache_entries > 0 && self.max_cache_bytes > 0 && !oversized {
            // Keep the cache comfortably below 75% of the RAM ceiling by
            // evicting lowest-priority entries under governor pressure.
            while governor.max_bytes() < usize::MAX
                && governor.allocated_bytes() > (governor.max_bytes() * 3) / 4
                && !self.cache.is_empty()
            {
                self.evict_one_lowest_priority();
            }
            let replacing = self.cache.contains_key(&hash);
            while !self.cache.is_empty()
                && ((!replacing && self.cache.len() >= self.max_cache_entries)
                    || self.cached_bytes.saturating_add(entry_bytes) > self.max_cache_bytes)
            {
                self.evict_one_lowest_priority();
            }
            if let Some(old) = self.cache.insert(
                hash,
                CacheEntry {
                    node_id: id,
                    packet: Arc::clone(&packet),
                    cost_us,
                    size_bytes: entry_bytes,
                    priority: entry_priority(self.global_clock, cost_us, entry_bytes),
                },
            ) {
                // Replacing the same hash must not double-count its bytes.
                self.cached_bytes = self.cached_bytes.saturating_sub(old.size_bytes);
            }
            self.cached_bytes = self.cached_bytes.saturating_add(entry_bytes);
        }

        visiting.remove(&id);
        Ok(packet)
    }

    fn hash_node(
        &self,
        id: NodeId,
        ctx: &EvalContext,
        memo: &mut HashMap<HashKey, OpHash>,
        visiting: &mut HashSet<NodeId>,
    ) -> Result<OpHash, NodeError> {
        // A node can be reached more than once under different render states
        // once a cartridge rewrites time per port (e.g. two `TimeOffset`
        // branches feeding one merge), so memoize on the state as well as id.
        let scale = ctx.proxy_scale();
        let memo_key = (
            id,
            ctx.time().map(|time| canonical_f64(time).to_bits()),
            ctx.view().map(str::to_string),
            scale.to_bits(),
            ctx.project_dir()
                .map(|path| path.as_os_str().to_os_string()),
            ctx.viewport_roi(),
            ctx.clip_output_to_format(),
        );
        if let Some(hash) = memo.get(&memo_key) {
            return Ok(*hash);
        }

        let node = self.nodes.get(&id).ok_or(NodeError::UnknownNode(id.0))?;
        if !visiting.insert(id) {
            return Err(NodeError::CycleDetected {
                from: id.0,
                to: id.0,
            });
        }

        let mut hasher = blake3::Hasher::new();
        hasher.update(b"tanova-op-v1");
        hasher.update(&(node.kind.len() as u64).to_le_bytes());
        hasher.update(node.kind.as_bytes());
        // Bypass state is part of the operation: a disabled node passes its
        // input through instead of evaluating, so it must never share a cache
        // entry with the enabled node it replaced.
        hasher.update(&[u8::from(node.disabled)]);
        // Proxy scale is part of the operation: a node evaluated at 1:2 must
        // never reuse a packet hashed at 1:1. When scale == 1.0 (the default)
        // no tag is written, so OpHash bytes stay identical to before.
        if (scale - 1.0).abs() > 1e-6 {
            hasher.update(b"proxy");
            hasher.update(&scale.to_bits().to_le_bytes());
        }

        // Cartridges choose their inputs from the node's own context (live
        // knobs plus the requested frame), so build it exactly like `pull`.
        // Animated knobs are resolved at the requested frame, which makes the
        // frame-accurate value part of the operation hash.
        let resolved_knobs = self.resolve_node_knobs(id, ctx)?;
        let mut node_ctx = ctx.clone();
        node_ctx.insert(resolved_knobs.clone());
        if let Some(time) = node_ctx.time() {
            // Frame time is part of the operation: the same node at a
            // different frame must never reuse a packet.
            hasher.update(b"time");
            hasher.update(&canonical_f64(time).to_bits().to_le_bytes());
        }
        resolved_knobs.feed_hash(&mut hasher);
        let salt = node.implementation.as_ref().map_or(0, |implementation| {
            implementation.cache_salt(&resolved_knobs, ctx.project_dir())
        });
        if salt != 0 {
            hasher.update(b"cache_salt");
            hasher.update(&salt.to_le_bytes());
        }
        feed_eval_context(&mut hasher, &node_ctx);

        let mut edges: Vec<Edge> = self
            .edges
            .iter()
            .filter(|edge| edge.to_node == id)
            .copied()
            .collect();
        edges.sort_by_key(|edge| (edge.to_port, edge.from_node, edge.from_port));
        let connected_ports: Vec<PortId> = edges.iter().map(|edge| edge.to_port).collect();

        let requested: Vec<(PortId, EvalContext)> = if node.disabled {
            connected_ports
                .iter()
                .filter(|port| port.0 == 0)
                .map(|&port| (port, node_ctx.clone()))
                .collect()
        } else {
            match node.implementation.as_ref() {
                Some(implementation) => implementation.upstream_inputs(&node_ctx, &connected_ports),
                None => connected_ports
                    .iter()
                    .map(|&port| (port, node_ctx.clone()))
                    .collect(),
            }
        };

        // Hash only the ports the cartridge actually pulls: an unselected
        // `Switch` branch is never evaluated, so changing it must not
        // invalidate the active branch's cache entry.
        let mut pulled: Vec<(PortId, Edge, EvalContext)> = requested
            .into_iter()
            .filter_map(|(port, port_ctx)| {
                edges
                    .iter()
                    .find(|edge| edge.to_port == port)
                    .map(|edge| (port, *edge, port_ctx))
            })
            .collect();
        pulled.sort_by_key(|(port, edge, _)| (*port, edge.from_node, edge.from_port));
        pulled.dedup_by_key(|(port, _, _)| *port);

        hasher.update(&(pulled.len() as u64).to_le_bytes());
        for (port, edge, port_ctx) in pulled {
            hasher.update(&port.0.to_le_bytes());
            hasher.update(&edge.from_port.0.to_le_bytes());
            let upstream = self.hash_node(edge.from_node, &port_ctx, memo, visiting)?;
            hasher.update(upstream.as_bytes());
        }

        visiting.remove(&id);
        let hash = OpHash::from(hasher.finalize());
        memo.insert(memo_key, hash);
        Ok(hash)
    }
}

/// Memoization key for [`Dag::hash_node`]: a node plus the render state that
/// affects its upstream selection.
type HashKey = (
    NodeId,
    Option<u64>,
    Option<String>,
    u32,
    Option<std::ffi::OsString>,
    Option<crate::ViewportRoi>,
    bool,
);

fn knob_as_f64(value: &KnobValue) -> Option<f64> {
    match value {
        KnobValue::Float(value) => Some(*value),
        KnobValue::Int(value) => Some(*value as f64),
        KnobValue::Bool(value) => Some(if *value { 1.0 } else { 0.0 }),
        KnobValue::Color(color) => Some(color[0] as f64),
        KnobValue::Text(_) => None,
    }
}

fn node_aliases(node: &DagNode) -> Vec<String> {
    let mut aliases = Vec::new();
    if let Some(KnobValue::Text(name)) = node.knobs.get("name") {
        let trimmed = name.trim();
        if !trimmed.is_empty() {
            aliases.push(trimmed.to_string());
        }
    }
    aliases.push(format!("{}{}", node.kind, node.id.0));
    aliases.push(format!("#{}", node.id.0));
    aliases.sort();
    aliases.dedup();
    aliases
}

fn extract_value_references(expr: &str) -> Vec<String> {
    let chars: Vec<char> = expr.chars().collect();
    let mut references = Vec::new();
    let mut index = 0;
    while index < chars.len() {
        if chars[index] != '[' {
            index += 1;
            continue;
        }
        let start = index + 1;
        let mut depth = 1usize;
        index += 1;
        while index < chars.len() && depth > 0 {
            match chars[index] {
                '[' => depth += 1,
                ']' => depth -= 1,
                _ => {}
            }
            index += 1;
        }
        if depth != 0 {
            break;
        }
        let end = index.saturating_sub(1);
        let inner: String = chars[start..end].iter().collect();
        let tokens: Vec<&str> = inner.split_whitespace().collect();
        if tokens.len() >= 2 && tokens[0] == "value" {
            let key = tokens[1..].join(" ");
            if !key.is_empty() {
                references.push(key);
            }
        }
    }
    references.sort();
    references.dedup();
    references
}

fn extract_bare_identifiers(expr: &str) -> Vec<String> {
    let chars: Vec<char> = expr.chars().collect();
    let mut identifiers = Vec::new();
    let mut index = 0;
    let mut bracket_depth = 0usize;
    while index < chars.len() {
        match chars[index] {
            '[' => {
                bracket_depth += 1;
                index += 1;
                continue;
            }
            ']' => {
                bracket_depth = bracket_depth.saturating_sub(1);
                index += 1;
                continue;
            }
            _ => {}
        }
        if bracket_depth > 0 {
            index += 1;
            continue;
        }
        let character = chars[index];
        if character.is_ascii_alphabetic() || character == '_' {
            let start = index;
            index += 1;
            while index < chars.len()
                && (chars[index].is_ascii_alphanumeric() || chars[index] == '_')
            {
                index += 1;
            }
            let identifier: String = chars[start..index].iter().collect();
            let mut lookahead = index;
            while lookahead < chars.len() && chars[lookahead].is_whitespace() {
                lookahead += 1;
            }
            let is_function = chars.get(lookahead) == Some(&'(');
            if !is_function && !matches!(identifier.as_str(), "frame" | "true" | "false") {
                identifiers.push(identifier);
            }
            continue;
        }
        index += 1;
    }
    identifiers.sort();
    identifiers.dedup();
    identifiers
}

fn evaluate_knob_expression(
    base: &KnobValue,
    knob: &str,
    expr: &str,
    env: &TclEvalEnv,
) -> Result<(KnobValue, Option<f64>), NodeError> {
    let invalid = |error: crate::expr::ExprError| NodeError::InvalidKnob {
        knob: knob.to_string(),
        reason: error.to_string(),
    };
    let numeric_expr = expr.strip_prefix('=').unwrap_or(expr);
    match base {
        KnobValue::Float(_) => {
            let value = eval_tcl_expr(numeric_expr, env).map_err(invalid)?;
            Ok((KnobValue::Float(value), Some(value)))
        }
        KnobValue::Int(_) => {
            let value = eval_tcl_expr(numeric_expr, env).map_err(invalid)?;
            let coerced = value.round() as i64;
            Ok((KnobValue::Int(coerced), Some(coerced as f64)))
        }
        KnobValue::Bool(_) => {
            let value = eval_tcl_expr(numeric_expr, env).map_err(invalid)?;
            let truthy = value != 0.0;
            Ok((
                KnobValue::Bool(truthy),
                Some(if truthy { 1.0 } else { 0.0 }),
            ))
        }
        KnobValue::Color(_) => {
            let value = eval_tcl_expr(numeric_expr, env).map_err(invalid)?;
            let channel = value as f32;
            Ok((
                KnobValue::Color([channel, channel, channel, channel]),
                Some(value),
            ))
        }
        KnobValue::Text(_) => {
            let source = expr.strip_prefix('=').unwrap_or(expr);
            let expanded = expand_tcl_string(source, env).map_err(invalid)?;
            Ok((KnobValue::Text(expanded), None))
        }
    }
}

fn is_format_extent_knob(name: &str) -> bool {
    matches!(
        name,
        "format_width" | "format_height" | "box_min" | "box_max"
    )
}

impl Default for Dag {
    fn default() -> Self {
        Self::new()
    }
}

/// Serializes a knob as Nuke `{curve ...}` syntax when it is animated.
///
/// Returns `None` for static knobs so the caller keeps the exact scalar text
/// it has always emitted. A single-channel animation serializes as one curve;
/// a multi-channel (Color) animation serializes as the nested
/// `{{curve ...} {curve ...} <static> <static>}` tuple the parser reads back.
fn serialize_animated_knob(
    curves: Option<&Vec<AnimationCurve>>,
    value: &KnobValue,
) -> Option<String> {
    let curves = curves?;
    if curves.is_empty() || curves.iter().all(|curve| curve.is_empty()) {
        return None;
    }
    if curves.len() == 1 {
        return Some(curves[0].to_nuke_tcl());
    }

    let mut channels = Vec::with_capacity(curves.len());
    for (index, curve) in curves.iter().enumerate() {
        if curve.is_empty() {
            let static_value = match value {
                KnobValue::Color(rgba) => rgba.get(index).copied().unwrap_or(0.0) as f64,
                _ => 0.0,
            };
            channels.push(static_value.to_string());
        } else {
            channels.push(curve.to_nuke_tcl());
        }
    }
    Some(format!("{{ {} }}", channels.join(" ")))
}

/// Formats one knob value for `.nk` serialization.
fn format_knob_value(value: &KnobValue) -> String {
    match value {
        KnobValue::Float(value) => {
            if value.fract() == 0.0 {
                format!("{value:.1}")
            } else {
                format!("{value}")
            }
        }
        KnobValue::Int(value) => value.to_string(),
        KnobValue::Bool(value) => {
            if *value {
                "true".to_string()
            } else {
                "false".to_string()
            }
        }
        KnobValue::Text(text) => format!("\"{}\"", escape_tcl_text(text)),
        KnobValue::Color(channels) => format!(
            "{{{} {} {} {}}}",
            channels[0], channels[1], channels[2], channels[3]
        ),
    }
}

/// Escapes text for a double-quoted TCL string.
fn escape_tcl_text(text: &str) -> String {
    let mut escaped = String::with_capacity(text.len());
    for character in text.chars() {
        match character {
            '\\' => escaped.push_str("\\\\"),
            '"' => escaped.push_str("\\\""),
            '\n' => escaped.push_str("\\n"),
            '\t' => escaped.push_str("\\t"),
            _ => escaped.push(character),
        }
    }
    escaped
}

/// Feeds the viewer part of the render state the hash contract covers.
///
/// Frame time is hashed separately by [`Dag::hash_node`], because a cartridge
/// may rewrite it per port (e.g. `TimeOffset`) and the active time must reach
/// that node's cache key.
fn feed_eval_context(hasher: &mut blake3::Hasher, ctx: &EvalContext) {
    hasher.update(b"ctx");

    match ctx.view() {
        Some(view) => {
            hasher.update(&[1]);
            hasher.update(&(view.len() as u64).to_le_bytes());
            hasher.update(view.as_bytes());
        }
        None => {
            hasher.update(&[0]);
        }
    }

    if let Some(format) = ctx.project_format() {
        hasher.update(b"project-format");
        hasher.update(&format.width.to_le_bytes());
        hasher.update(&format.height.to_le_bytes());
    }

    if ctx.clip_output_to_format() {
        hasher.update(b"clip-output-to-format");
    }

    if let Some(roi) = ctx.viewport_roi() {
        hasher.update(b"viewport-roi");
        for bound in [roi.min_x, roi.min_y, roi.max_x, roi.max_y] {
            hasher.update(&bound.to_le_bytes());
        }
        hasher.update(&roi.format_height.to_le_bytes());
    }

    if let Some(dir) = ctx.project_dir() {
        let bytes = dir.as_os_str().as_encoded_bytes();
        hasher.update(b"project-dir");
        hasher.update(&(bytes.len() as u64).to_le_bytes());
        hasher.update(bytes);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::UndoStack;
    use crate::types::Time;

    #[test]
    fn clip_marker_changes_hash_only_while_present() {
        let mut dag = Dag::new();
        let id = NodeId(1);
        dag.insert_node(DagNode::new(id, "ClipHashProbe"))
            .expect("probe");
        let mut ctx = EvalContext::new();
        let original = dag.compute_op_hash(id, &ctx).expect("original hash");
        ctx.insert(crate::ClipOutputToFormat);
        assert_ne!(
            dag.compute_op_hash(id, &ctx).expect("clipped hash"),
            original
        );
        ctx.remove::<crate::ClipOutputToFormat>();
        assert_eq!(
            dag.compute_op_hash(id, &ctx).expect("restored hash"),
            original
        );
    }

    struct CountingNode {
        counter: Arc<AtomicUsize>,
        tag: u64,
    }

    impl NodeTrait for CountingNode {
        fn evaluate(&self, _ctx: &EvalContext, inputs: &[Packet]) -> Result<Packet, NodeError> {
            self.counter.fetch_add(1, Ordering::SeqCst);
            let mut packet = Packet::new();
            packet.insert(self.tag);
            packet.insert(inputs.len());
            Ok(packet)
        }

        fn serialize_to_tcl(&self) -> String {
            format!("CountingNode {{ tag {tag} }}", tag = self.tag)
        }
    }

    struct PanickingNode;

    impl NodeTrait for PanickingNode {
        fn evaluate(&self, _ctx: &EvalContext, _inputs: &[Packet]) -> Result<Packet, NodeError> {
            panic!("dag airbag test");
        }

        fn serialize_to_tcl(&self) -> String {
            "PanickingNode {}".to_string()
        }
    }

    struct BumpingNode {
        epoch: RenderEpoch,
    }

    impl NodeTrait for BumpingNode {
        fn evaluate(&self, _ctx: &EvalContext, _inputs: &[Packet]) -> Result<Packet, NodeError> {
            self.epoch.bump();
            Ok(Packet::new())
        }

        fn serialize_to_tcl(&self) -> String {
            "BumpingNode {}".to_string()
        }
    }

    struct GovernorProbe;

    impl NodeTrait for GovernorProbe {
        fn evaluate(&self, ctx: &EvalContext, _inputs: &[Packet]) -> Result<Packet, NodeError> {
            let governor = ctx
                .governor()
                .ok_or_else(|| NodeError::Other("governor was not injected".to_string()))?;
            let mut packet = Packet::new();
            packet.insert(governor.max_bytes());
            Ok(packet)
        }

        fn serialize_to_tcl(&self) -> String {
            "GovernorProbe {}".to_string()
        }
    }

    struct TagNode(u32);

    impl NodeTrait for TagNode {
        fn evaluate(&self, _ctx: &EvalContext, _inputs: &[Packet]) -> Result<Packet, NodeError> {
            let mut packet = Packet::new();
            packet.insert(self.0);
            Ok(packet)
        }

        fn serialize_to_tcl(&self) -> String {
            format!("TagNode {{ tag {} }}", self.0)
        }
    }

    struct PortProbe;

    impl NodeTrait for PortProbe {
        fn evaluate(&self, _ctx: &EvalContext, inputs: &[Packet]) -> Result<Packet, NodeError> {
            let report: Vec<(bool, Option<u32>)> = inputs
                .iter()
                .map(|packet| (packet.is_empty(), packet.get::<u32>().copied()))
                .collect();
            let mut packet = Packet::new();
            packet.insert(report);
            Ok(packet)
        }

        fn serialize_to_tcl(&self) -> String {
            "PortProbe {}".to_string()
        }
    }

    fn counting_node(counter: &Arc<AtomicUsize>, tag: u64) -> Arc<dyn NodeTrait> {
        Arc::new(CountingNode {
            counter: Arc::clone(counter),
            tag,
        })
    }

    fn chain(implementation: bool) -> (Dag, Arc<AtomicUsize>) {
        let counter = Arc::new(AtomicUsize::new(0));
        let mut dag = Dag::new();

        if implementation {
            dag.add_node_with_implementation(NodeId(1), "Source", counting_node(&counter, 1))
                .unwrap();
            dag.add_node_with_implementation(NodeId(2), "Sink", counting_node(&counter, 2))
                .unwrap();
        } else {
            dag.add_node(NodeId(1), "Source").unwrap();
            dag.add_node(NodeId(2), "Sink").unwrap();
        }

        dag.connect_edge(Edge::new(NodeId(1), PortId(0), NodeId(2), PortId(0)))
            .unwrap();
        (dag, counter)
    }

    #[test]
    fn rejects_cycles() {
        let (mut dag, _) = chain(false);

        let error = dag
            .connect_edge(Edge::new(NodeId(2), PortId(0), NodeId(1), PortId(0)))
            .expect_err("A -> B -> A must be rejected");

        assert!(
            matches!(error, NodeError::CycleDetected { from: 2, to: 1 }),
            "unexpected error: {error:?}"
        );

        let self_loop = dag.connect_edge(Edge::new(NodeId(1), PortId(0), NodeId(1), PortId(0)));
        assert!(matches!(
            self_loop,
            Err(NodeError::CycleDetected { from: 1, to: 1 })
        ));
        assert_eq!(dag.edge_count(), 1);
    }

    #[test]
    fn connect_rejects_cycles_with_the_documented_error() {
        let (mut dag, _) = chain(false);

        let error = dag
            .connect(NodeId(2), NodeId(1), PortId(0))
            .expect_err("B -> A must be rejected");
        assert_eq!(
            error,
            NodeError::Other("Cyclic connection rejected".to_string())
        );

        let self_loop = dag
            .connect(NodeId(1), NodeId(1), PortId(0))
            .expect_err("A -> A must be rejected");
        assert_eq!(
            self_loop,
            NodeError::Other("Cyclic connection rejected".to_string())
        );
        assert_eq!(dag.edge_count(), 1);
    }

    #[test]
    fn connect_accepts_an_acyclic_edge() {
        let mut dag = Dag::new();
        dag.add_node(NodeId(1), "Source").unwrap();
        dag.add_node(NodeId(2), "Sink").unwrap();

        dag.connect(NodeId(1), NodeId(2), PortId(1))
            .expect("forward edge should connect");

        let edge = dag.edges().next().copied().expect("edge recorded");
        assert_eq!(edge.from_node, NodeId(1));
        assert_eq!(edge.from_port, PortId(0));
        assert_eq!(edge.to_node, NodeId(2));
        assert_eq!(edge.to_port, PortId(1));
    }

    #[test]
    fn add_node_command_records_canvas_coordinates() {
        let command = UndoableCommand::AddNode {
            id: NodeId(1),
            kind: "Constant".to_string(),
            x: 12.5,
            y: -4.0,
        };

        let mut dag = Dag::new();
        dag.apply_command(command.clone())
            .expect("AddNode should apply");
        let node = dag.node(NodeId(1)).expect("node exists");
        assert_eq!((node.x, node.y), (12.5, -4.0));

        // Undo removes the node, and redo restores the same coordinates.
        dag.apply_command(command.inverse())
            .expect("undo should apply");
        assert!(dag.node(NodeId(1)).is_none());

        dag.apply_command(command.inverse().inverse())
            .expect("redo should apply");
        let node = dag.node(NodeId(1)).expect("node re-created");
        assert_eq!((node.x, node.y), (12.5, -4.0));
    }

    #[test]
    fn project_dir_changes_hash_and_absence_preserves_legacy_bytes() {
        use crate::ProjectDir;

        let mut dag = Dag::new();
        let id = NodeId(1);
        let kind = "ProjectDirHashProbe";
        dag.add_node(id, kind).expect("probe node");
        let mut context = EvalContext::new();

        // Reconstruct the pre-ProjectDir hash for an enabled leaf at default
        // scale without time or view.
        let mut legacy = blake3::Hasher::new();
        legacy.update(b"tanova-op-v1");
        legacy.update(&(kind.len() as u64).to_le_bytes());
        legacy.update(kind.as_bytes());
        legacy.update(&[0]);
        dag.node(id)
            .expect("probe node")
            .knobs
            .feed_hash(&mut legacy);
        legacy.update(b"ctx");
        legacy.update(&[0]);
        legacy.update(&0u64.to_le_bytes());
        let expected = OpHash::from(legacy.finalize());
        assert_eq!(
            dag.compute_op_hash(id, &context).expect("legacy hash"),
            expected
        );

        context.insert(ProjectDir("show/a".into()));
        let first = dag.compute_op_hash(id, &context).expect("project A hash");
        context.insert(ProjectDir("show/b".into()));
        let second = dag.compute_op_hash(id, &context).expect("project B hash");
        assert_ne!(first, expected);
        assert_ne!(first, second);
        context.remove::<ProjectDir>();
        assert_eq!(
            dag.compute_op_hash(id, &context)
                .expect("hash without directory"),
            expected
        );
    }

    #[test]
    fn op_hash_is_deterministic_and_reacts_to_changes() {
        let mut ctx = EvalContext::new();
        ctx.insert(Time(1.0));
        ctx.insert(crate::types::View("main".to_string()));

        let (dag, _) = chain(false);
        let baseline = dag.compute_op_hash(NodeId(2), &ctx).unwrap();
        assert_eq!(baseline, dag.compute_op_hash(NodeId(2), &ctx).unwrap());
        assert_eq!(baseline.to_hex().len(), 64);

        // An identical graph built in a different node order hashes the same.
        let mut twin = Dag::new();
        twin.add_node(NodeId(2), "Sink").unwrap();
        twin.add_node(NodeId(1), "Source").unwrap();
        twin.connect_edge(Edge::new(NodeId(1), PortId(0), NodeId(2), PortId(0)))
            .unwrap();
        assert_eq!(baseline, twin.compute_op_hash(NodeId(2), &ctx).unwrap());

        let mut changed_upstream = chain(false).0;
        changed_upstream
            .set_knob(NodeId(1), "gain", KnobValue::Float(2.0))
            .unwrap();
        let upstream_hash = changed_upstream.compute_op_hash(NodeId(2), &ctx).unwrap();
        assert_ne!(baseline, upstream_hash);

        let mut changed_downstream = chain(false).0;
        changed_downstream
            .set_knob(NodeId(2), "mix", KnobValue::Float(0.25))
            .unwrap();
        let downstream_hash = changed_downstream.compute_op_hash(NodeId(2), &ctx).unwrap();
        assert_ne!(baseline, downstream_hash);
        assert_ne!(upstream_hash, downstream_hash);

        let mut later_ctx = ctx.clone();
        later_ctx.insert(Time(2.0));
        assert_ne!(
            baseline,
            dag.compute_op_hash(NodeId(2), &later_ctx).unwrap()
        );

        let mut other_view = ctx.clone();
        other_view.insert(crate::types::View("other".to_string()));
        assert_ne!(
            baseline,
            dag.compute_op_hash(NodeId(2), &other_view).unwrap()
        );
    }

    #[test]
    fn lazy_pull_caches_until_knobs_change() {
        let (mut dag, counter) = chain(true);
        let ctx = EvalContext::new();
        let governor = MemoryGovernor::new(usize::MAX);
        let epoch = RenderEpoch::new();

        let first = dag
            .evaluate_pull(NodeId(2), &ctx, &governor, &epoch, epoch.current())
            .unwrap();
        assert_eq!(counter.load(Ordering::SeqCst), 2, "source + sink");
        assert_eq!(first.get::<usize>(), Some(&1));

        let second = dag
            .evaluate_pull(NodeId(2), &ctx, &governor, &epoch, epoch.current())
            .unwrap();
        assert_eq!(counter.load(Ordering::SeqCst), 2, "cache hit");
        assert!(Arc::ptr_eq(&first, &second));

        // Changing an upstream knob invalidates the source and the sink.
        dag.set_knob(NodeId(1), "gain", KnobValue::Float(4.0))
            .unwrap();
        dag.evaluate_pull(NodeId(2), &ctx, &governor, &epoch, epoch.current())
            .unwrap();
        assert_eq!(counter.load(Ordering::SeqCst), 4);

        // Changing only the sink re-evaluates the sink; the source stays cached.
        dag.set_knob(NodeId(2), "mix", KnobValue::Float(0.5))
            .unwrap();
        dag.evaluate_pull(NodeId(2), &ctx, &governor, &epoch, epoch.current())
            .unwrap();
        assert_eq!(counter.load(Ordering::SeqCst), 5);
    }

    #[test]
    fn pull_aborts_when_epoch_is_bumped_mid_evaluation() {
        let epoch = RenderEpoch::new();
        let mut dag = Dag::new();
        dag.add_node_with_implementation(
            NodeId(1),
            "Bumping",
            Arc::new(BumpingNode {
                epoch: epoch.clone(),
            }),
        )
        .unwrap();

        let error = dag
            .evaluate_pull(
                NodeId(1),
                &EvalContext::new(),
                &MemoryGovernor::new(usize::MAX),
                &epoch,
                epoch.current(),
            )
            .expect_err("bumped epoch must preempt the pull");

        assert!(matches!(error, NodeError::Preempted));
        assert!(dag.cache().is_empty());
    }

    #[test]
    fn proxy_op_hash_does_not_collide_between_full_and_half_scale() {
        use crate::ProxyScale;

        struct ProxyProbe;
        impl NodeTrait for ProxyProbe {
            fn evaluate(&self, ctx: &EvalContext, _: &[Packet]) -> Result<Packet, NodeError> {
                let mut packet = Packet::new();
                packet.insert(ProxyScale::scale_dim(256, ctx.proxy_scale()));
                Ok(packet)
            }

            fn serialize_to_tcl(&self) -> String {
                "ProxyProbe {}".into()
            }
        }

        let mut dag = Dag::new();
        let node = NodeId(1);
        dag.add_node_with_implementation(node, "ProxyProbe", Arc::new(ProxyProbe))
            .unwrap();
        let mut ctx = EvalContext::new();
        let legacy_hash = dag.compute_op_hash(node, &ctx).unwrap();
        ctx.insert(ProxyScale(1.0));
        assert_eq!(dag.compute_op_hash(node, &ctx).unwrap(), legacy_hash);
        let governor = MemoryGovernor::new(1024);
        let epoch = RenderEpoch::new();
        let full = dag.evaluate_pull(node, &ctx, &governor, &epoch, 0).unwrap();
        ctx.insert(ProxyScale(0.5));
        let half_hash = dag.compute_op_hash(node, &ctx).unwrap();
        let half = dag.evaluate_pull(node, &ctx, &governor, &epoch, 0).unwrap();
        assert_ne!(legacy_hash, half_hash);
        assert!(Arc::ptr_eq(&dag.cache()[&legacy_hash].packet, &full));
        assert!(Arc::ptr_eq(&dag.cache()[&half_hash].packet, &half));
        assert_eq!(full.get::<u32>(), Some(&256));
        assert_eq!(half.get::<u32>(), Some(&128));
    }

    #[test]
    fn panics_are_recorded_on_the_node() {
        let mut dag = Dag::new();
        dag.add_node_with_implementation(NodeId(1), "Panicking", Arc::new(PanickingNode))
            .unwrap();

        let error = dag
            .evaluate_pull(
                NodeId(1),
                &EvalContext::new(),
                &MemoryGovernor::new(usize::MAX),
                &RenderEpoch::new(),
                0,
            )
            .expect_err("panic must surface as an error");

        match error {
            NodeError::Panic(message) => assert!(message.contains("dag airbag test")),
            other => panic!("expected NodeError::Panic, got {other:?}"),
        }
        assert_eq!(
            dag.node(NodeId(1)).unwrap().crashed.as_deref(),
            Some("dag airbag test")
        );
        assert!(dag.cache().is_empty());
    }

    #[test]
    fn governor_is_injected_into_the_eval_context() {
        let mut dag = Dag::new();
        dag.add_node_with_implementation(NodeId(1), "GovernorProbe", Arc::new(GovernorProbe))
            .unwrap();

        let governor = MemoryGovernor::new(4096);
        let packet = dag
            .evaluate_pull(
                NodeId(1),
                &EvalContext::new(),
                &governor,
                &RenderEpoch::new(),
                0,
            )
            .expect("governor probe should evaluate");

        assert_eq!(
            packet.get::<usize>(),
            Some(&4096),
            "the cartridge must see the kernel's governor through EvalContext"
        );
    }

    #[test]
    fn sparse_ports_keep_nuke_input_indices() {
        let mut dag = Dag::new();
        dag.add_node_with_implementation(NodeId(1), "TagB", Arc::new(TagNode(11)))
            .unwrap();
        dag.add_node_with_implementation(NodeId(3), "TagA", Arc::new(TagNode(33)))
            .unwrap();
        dag.add_node_with_implementation(NodeId(2), "PortProbe", Arc::new(PortProbe))
            .unwrap();

        // B (0) and mask (2) are connected; A (1) is intentionally empty.
        dag.connect_edge(Edge::new(NodeId(1), PortId(0), NodeId(2), PortId(0)))
            .unwrap();
        dag.connect_edge(Edge::new(NodeId(3), PortId(0), NodeId(2), PortId(2)))
            .unwrap();

        let packet = dag
            .evaluate_pull(
                NodeId(2),
                &EvalContext::new(),
                &MemoryGovernor::new(usize::MAX),
                &RenderEpoch::new(),
                0,
            )
            .expect("probe should evaluate");

        let report = packet
            .get::<Vec<(bool, Option<u32>)>>()
            .expect("probe report");

        assert_eq!(report.len(), 3, "inputs are indexed by port, not edge");
        assert_eq!(report[0], (false, Some(11)));
        assert_eq!(report[1], (true, None), "port 1 must be an empty slot");
        assert_eq!(report[2], (false, Some(33)));
    }

    #[test]
    fn unknown_kinds_get_a_passthrough_implementation() {
        let mut dag = Dag::new();
        dag.add_node_with_implementation(NodeId(1), "Source", Arc::new(TagNode(7)))
            .unwrap();
        dag.add_node(NodeId(2), "Foundry_CameraShake").unwrap();
        dag.connect_edge(Edge::new(NodeId(1), PortId(0), NodeId(2), PortId(0)))
            .unwrap();

        assert!(
            dag.node(NodeId(2)).unwrap().implementation.is_some(),
            "unknown kinds must not be left without an implementation"
        );

        let packet = dag
            .evaluate_pull(
                NodeId(2),
                &EvalContext::new(),
                &MemoryGovernor::new(usize::MAX),
                &RenderEpoch::new(),
                0,
            )
            .expect("passthrough should evaluate");
        assert_eq!(
            packet.get::<u32>(),
            Some(&7),
            "port 0 must be forwarded untouched"
        );
    }

    #[test]
    fn export_uses_nuke_stack_syntax_and_live_knobs() {
        let mut dag = Dag::new();
        dag.add_node(NodeId(1), "Source").unwrap();
        dag.add_node(NodeId(2), "Sink").unwrap();
        dag.connect_edge(Edge::new(NodeId(1), PortId(0), NodeId(2), PortId(0)))
            .unwrap();
        dag.set_knob(NodeId(1), "gain", KnobValue::Float(2.0))
            .unwrap();
        dag.set_knob(NodeId(2), "secret_knob", KnobValue::Int(42))
            .unwrap();

        let text = dag.export_to_tcl();
        assert!(text.starts_with("version "), "missing header: {text}");
        assert!(text.contains("push $N1"), "missing upstream push: {text}");
        assert!(
            text.contains("set N1 [stack 0]"),
            "missing var capture: {text}"
        );
        assert!(
            text.contains("set N2 [stack 0]"),
            "missing var capture: {text}"
        );
        assert!(
            text.contains("gain 2.0"),
            "float knobs must survive: {text}"
        );
        assert!(
            text.contains("secret_knob 42"),
            "unknown-node knobs must survive: {text}"
        );
        assert!(text.contains("inputs 1"), "input count missing: {text}");
    }

    #[test]
    fn removal_snapshot_restores_knobs_position_and_both_edges() {
        let mut dag = Dag::new();
        dag.add_node_at(NodeId(1), "Constant", 10.0, 20.0).unwrap();
        dag.add_node_at(NodeId(2), "Grade", 10.0, 144.0).unwrap();
        dag.add_node_at(NodeId(3), "Blur", 10.0, 268.0).unwrap();
        dag.connect_edge(Edge::new(NodeId(1), PortId(0), NodeId(2), PortId(0)))
            .unwrap();
        dag.connect_edge(Edge::new(NodeId(2), PortId(0), NodeId(3), PortId(0)))
            .unwrap();

        // A non-default knob value is the part a naive undo would lose.
        let edited = KnobValue::Color([0.5, 1.25, 2.0, 0.75]);
        dag.set_knob(NodeId(2), "multiply", edited.clone()).unwrap();

        let command = dag.removal_command(NodeId(2)).expect("live snapshot");
        match &command {
            UndoableCommand::RemoveNode {
                x,
                y,
                knobs,
                edges,
                kind,
                ..
            } => {
                assert_eq!(kind, "Grade");
                assert_eq!((*x, *y), (10.0, 144.0));
                assert_eq!(knobs.get("multiply"), Some(&edited));
                assert_eq!(edges.len(), 2, "both incident edges are captured");
            }
            other => panic!("expected RemoveNode, got {other:?}"),
        }

        dag.apply_command(command.clone()).unwrap();
        assert!(dag.node(NodeId(2)).is_none());
        assert_eq!(dag.edge_count(), 0, "no dangling edge may survive");
        assert!(
            dag.edges()
                .all(|edge| edge.from_node != NodeId(2) && edge.to_node != NodeId(2)),
            "removal must purge every incident edge"
        );

        dag.undo_command(&command).unwrap();
        let restored = dag.node(NodeId(2)).expect("Grade is back");
        assert_eq!((restored.x, restored.y), (10.0, 144.0));
        assert_eq!(restored.kind, "Grade");
        assert_eq!(restored.knobs.get("multiply"), Some(&edited));

        let edges: Vec<Edge> = dag.edges().copied().collect();
        assert_eq!(edges.len(), 2, "both wires must be restored: {edges:?}");
        assert!(edges.contains(&Edge::new(NodeId(1), PortId(0), NodeId(2), PortId(0))));
        assert!(edges.contains(&Edge::new(NodeId(2), PortId(0), NodeId(3), PortId(0))));

        // Redo must remove it again, still without dangling edges.
        dag.apply_command(command).unwrap();
        assert!(dag.node(NodeId(2)).is_none());
        assert_eq!(dag.edge_count(), 0);
    }

    #[test]
    fn restoring_a_node_that_still_exists_is_an_error() {
        let mut dag = Dag::new();
        dag.add_node_at(NodeId(1), "Grade", 0.0, 0.0).unwrap();
        let command = dag.removal_command(NodeId(1)).unwrap();

        assert!(matches!(
            dag.apply_command(command.inverse()),
            Err(NodeError::NodeAlreadyExists(1))
        ));
    }

    /// A cartridge that echoes a u32 input with an offset, simulating a simple
    /// transform for end-to-end evaluate_pull testing.
    struct OffsetNode(i32);

    impl NodeTrait for OffsetNode {
        fn evaluate(&self, _ctx: &EvalContext, inputs: &[Packet]) -> Result<Packet, NodeError> {
            let input = inputs
                .first()
                .and_then(|p| p.get::<u32>())
                .copied()
                .unwrap_or(0);
            let mut packet = Packet::new();
            packet.insert(input.wrapping_add(self.0 as u32));
            Ok(packet)
        }

        fn serialize_to_tcl(&self) -> String {
            format!("OffsetNode {{ offset {} }}", self.0)
        }
    }

    /// A cartridge that combines two u32 inputs by taking the first non-zero,
    /// simulating a simple merge for end-to-end evaluate_pull testing.
    struct MergePickNode;

    impl NodeTrait for MergePickNode {
        fn evaluate(&self, _ctx: &EvalContext, inputs: &[Packet]) -> Result<Packet, NodeError> {
            let value = inputs
                .iter()
                .find_map(|p| p.get::<u32>().copied())
                .filter(|&v| v != 0)
                .unwrap_or(0);
            let mut packet = Packet::new();
            packet.insert(value);
            Ok(packet)
        }

        fn serialize_to_tcl(&self) -> String {
            "MergePickNode {}".to_string()
        }
    }

    fn offset_factory(offset: i32) -> Arc<dyn NodeTrait> {
        Arc::new(OffsetNode(offset))
    }

    #[test]
    fn evaluate_pull_end_to_end_through_dag() {
        let mut dag = Dag::new();

        // Source A: constant value 1 (red) — no inputs, offset 1 → output 1
        dag.add_node_with_implementation(NodeId(1), "SourceA", offset_factory(1))
            .unwrap();

        // Source B: constant value 2 (blue) — no inputs, offset 2 → output 2
        dag.add_node_with_implementation(NodeId(2), "SourceB", offset_factory(2))
            .unwrap();

        // Transform on source A: offset by 100 → 1 + 100 = 101
        dag.add_node_with_implementation(NodeId(3), "Transform", offset_factory(100))
            .unwrap();

        // Merge: A over B (pick first non-zero) → picks 101
        dag.add_node_with_implementation(NodeId(4), "Merge2", Arc::new(MergePickNode))
            .unwrap();

        // Viewer: pulls from merge, offset 0 → passes through 101
        dag.add_node_with_implementation(NodeId(5), "Viewer", offset_factory(0))
            .unwrap();

        // Wire: SourceA(1) -> Transform(3) -> Merge2(4, port 0 = A)
        dag.connect_edge(Edge::new(NodeId(1), PortId(0), NodeId(3), PortId(0)))
            .unwrap();
        dag.connect_edge(Edge::new(NodeId(3), PortId(0), NodeId(4), PortId(0)))
            .unwrap();
        // Wire: SourceB(2) -> Merge2(4, port 1 = B)
        dag.connect_edge(Edge::new(NodeId(2), PortId(0), NodeId(4), PortId(1)))
            .unwrap();
        // Wire: Merge2(4) -> Viewer(5)
        dag.connect_edge(Edge::new(NodeId(4), PortId(0), NodeId(5), PortId(0)))
            .unwrap();

        let ctx = EvalContext::new();
        let governor = MemoryGovernor::new(usize::MAX);
        let epoch = RenderEpoch::new();
        let target_epoch = epoch.bump();

        let packet = dag
            .evaluate_pull(NodeId(5), &ctx, &governor, &epoch, target_epoch)
            .expect("evaluate_pull should succeed");
        let value = packet.get::<u32>().expect("viewer packet should carry u32");
        // SourceA(1) -> Transform(+100) = 101 -> Merge2 picks 101 (first non-zero)
        assert_eq!(
            *value, 101,
            "end-to-end evaluate_pull should produce transformed value"
        );
    }

    #[test]
    fn invalidate_downstream_keeps_upstream_cached() {
        let mut dag = Dag::new();

        // Chain: Constant(1) -> Transform(+10) -> Merge2(pick first)
        dag.add_node(NodeId(1), "Constant").unwrap();
        dag.node_mut(NodeId(1)).unwrap().implementation = Some(offset_factory(1));

        dag.add_node(NodeId(2), "Transform").unwrap();
        dag.node_mut(NodeId(2)).unwrap().implementation = Some(offset_factory(10));

        dag.add_node(NodeId(3), "Merge2").unwrap();
        dag.node_mut(NodeId(3)).unwrap().implementation = Some(Arc::new(MergePickNode));

        dag.connect_edge(Edge::new(NodeId(1), PortId(0), NodeId(2), PortId(0)))
            .unwrap();
        dag.connect_edge(Edge::new(NodeId(2), PortId(0), NodeId(3), PortId(0)))
            .unwrap();

        let ctx = EvalContext::new();
        let governor = MemoryGovernor::new(usize::MAX);
        let epoch = RenderEpoch::new();
        let target_epoch = epoch.bump();

        // Evaluate to populate cache: Constant=1, Transform=11, Merge2=11
        let _ = dag.evaluate_pull(NodeId(3), &ctx, &governor, &epoch, target_epoch);
        let cache_size_before = dag.cache().len();
        assert!(
            cache_size_before > 0,
            "cache should have entries after evaluation"
        );

        // Invalidate downstream of Transform (node 2): should remove Transform and Merge2
        dag.invalidate_downstream(NodeId(2));
        let cache_size_after = dag.cache().len();
        assert!(
            cache_size_after < cache_size_before,
            "downstream invalidation should reduce cache size"
        );

        // Re-evaluate: Constant should still be cached (its hash didn't change)
        let packet = dag
            .evaluate_pull(NodeId(3), &ctx, &governor, &epoch, target_epoch)
            .expect("re-evaluate should succeed");
        let value = packet.get::<u32>().expect("packet should carry u32");
        assert_eq!(
            *value, 11,
            "result should still be correct after downstream invalidation"
        );
    }

    #[test]
    fn set_disabled_bypasses_cartridge_and_invalidates_cache() {
        let mut dag = Dag::new();

        // Chain: Constant(1) -> Transform(+10) -> Merge2(pick first).
        dag.add_node(NodeId(1), "Constant").unwrap();
        dag.node_mut(NodeId(1)).unwrap().implementation = Some(offset_factory(1));
        dag.add_node(NodeId(2), "Transform").unwrap();
        dag.node_mut(NodeId(2)).unwrap().implementation = Some(offset_factory(10));
        dag.add_node(NodeId(3), "Merge2").unwrap();
        dag.node_mut(NodeId(3)).unwrap().implementation = Some(Arc::new(MergePickNode));
        dag.connect_edge(Edge::new(NodeId(1), PortId(0), NodeId(2), PortId(0)))
            .unwrap();
        dag.connect_edge(Edge::new(NodeId(2), PortId(0), NodeId(3), PortId(0)))
            .unwrap();

        let ctx = EvalContext::new();
        let governor = MemoryGovernor::new(usize::MAX);
        let epoch = RenderEpoch::new();
        let target_epoch = epoch.bump();

        // Enabled: Transform runs, 1 + 10 = 11.
        let packet = dag
            .evaluate_pull(NodeId(3), &ctx, &governor, &epoch, target_epoch)
            .unwrap();
        assert_eq!(*packet.get::<u32>().unwrap(), 11);

        // Bypass Transform: it must pass Constant(1) straight through and the
        // cache must not serve the stale enabled packet (11).
        let applied = dag
            .apply_command(UndoableCommand::SetDisabled {
                node: NodeId(2),
                disabled: true,
            })
            .unwrap();
        let packet = dag
            .evaluate_pull(NodeId(3), &ctx, &governor, &epoch, target_epoch)
            .unwrap();
        assert_eq!(
            *packet.get::<u32>().unwrap(),
            1,
            "bypassed Transform must pass Constant through, cache must not collide"
        );

        // Undo restores Transform: back to 11.
        dag.undo_command(&applied).unwrap();
        let packet = dag
            .evaluate_pull(NodeId(3), &ctx, &governor, &epoch, target_epoch)
            .unwrap();
        assert_eq!(*packet.get::<u32>().unwrap(), 11);

        // OpHash differentiation: disabled and enabled states never collide.
        let hash_enabled = dag.compute_op_hash(NodeId(2), &ctx).unwrap();
        dag.apply_command(UndoableCommand::SetDisabled {
            node: NodeId(2),
            disabled: true,
        })
        .unwrap();
        let hash_disabled = dag.compute_op_hash(NodeId(2), &ctx).unwrap();
        assert_ne!(hash_enabled, hash_disabled);

        // Disabled state survives Delete + Ctrl+Z: remove the disabled node,
        // then undo, and it comes back disabled.
        let remove_cmd = dag.enrich(UndoableCommand::RemoveNode {
            id: NodeId(2),
            kind: "Transform".to_string(),
            x: 0.0,
            y: 0.0,
            disabled: true,
            knobs: Box::new(KnobTable::new()),
            expressions: BTreeMap::new(),
            clone_source: None,
            group_source: None,
            edges: Vec::new(),
        });
        dag.apply_command(remove_cmd.clone()).unwrap();
        assert!(!dag.contains_node(NodeId(2)));
        dag.undo_command(&remove_cmd).unwrap();
        assert_eq!(dag.is_disabled(NodeId(2)), Some(true));
    }

    #[test]
    fn set_knob_coalesces_on_undo_stack() {
        let mut stack = UndoStack::new();

        stack.push(UndoableCommand::SetKnob {
            node: NodeId(1),
            knob: "translate".to_string(),
            value: KnobValue::Color([1.0, 2.0, 0.0, 1.0]),
            previous: KnobValue::Color([0.0, 0.0, 0.0, 1.0]),
        });
        stack.push(UndoableCommand::SetKnob {
            node: NodeId(1),
            knob: "translate".to_string(),
            value: KnobValue::Color([5.0, 6.0, 0.0, 1.0]),
            previous: KnobValue::Color([1.0, 2.0, 0.0, 1.0]),
        });
        stack.push(UndoableCommand::SetKnob {
            node: NodeId(1),
            knob: "translate".to_string(),
            value: KnobValue::Color([9.0, 10.0, 0.0, 1.0]),
            previous: KnobValue::Color([5.0, 6.0, 0.0, 1.0]),
        });

        // Three rapid SetKnobs should coalesce into one undo step
        assert!(stack.can_undo(), "should have one undo entry");
        assert!(!stack.can_redo(), "redo should be empty after push");

        let undone = stack.undo().expect("one coalesced undo step");
        match undone {
            UndoableCommand::SetKnob {
                value, previous, ..
            } => {
                assert_eq!(
                    value,
                    KnobValue::Color([9.0, 10.0, 0.0, 1.0]),
                    "coalesced value should be the last"
                );
                assert_eq!(
                    previous,
                    KnobValue::Color([0.0, 0.0, 0.0, 1.0]),
                    "coalesced previous should be the first"
                );
            }
            other => panic!("expected SetKnob, got {other:?}"),
        }
        assert!(!stack.can_undo(), "drag must undo in one step");
    }

    #[test]
    fn batch_rollback_on_cycle_detection() {
        use crate::dag::Edge;

        let mut dag = Dag::new();
        dag.add_node(NodeId(1), "Constant").unwrap();
        dag.add_node(NodeId(2), "Grade").unwrap();
        dag.add_node(NodeId(3), "Blur").unwrap();
        dag.connect_edge(Edge::new(NodeId(1), PortId(0), NodeId(2), PortId(0)))
            .unwrap();
        dag.connect_edge(Edge::new(NodeId(2), PortId(0), NodeId(3), PortId(0)))
            .unwrap();

        // Attempt to create a cycle: disconnect #1->#2, connect #3->#2.
        // #3->#2 would make #3 feed #2, but #2 already feeds #3, so this is a cycle.
        let batch = UndoableCommand::from_vec(vec![
            UndoableCommand::DisconnectEdge {
                from_node: NodeId(1),
                from_port: PortId(0),
                to_node: NodeId(2),
                to_port: PortId(0),
            },
            UndoableCommand::ConnectEdge {
                from_node: NodeId(3),
                from_port: PortId(0),
                to_node: NodeId(2),
                to_port: PortId(0),
            },
        ])
        .expect("batch should be created");

        let result = dag.apply_command(batch);
        assert!(
            matches!(result, Err(NodeError::CycleDetected { from: 3, to: 2 })),
            "expected cycle detection error, got {result:?}"
        );

        // The original wire #1->#2 must still be connected.
        let edges: Vec<Edge> = dag.edges().copied().collect();
        assert_eq!(edges.len(), 2, "both original edges must remain");
        assert!(edges.contains(&Edge::new(NodeId(1), PortId(0), NodeId(2), PortId(0))));
        assert!(edges.contains(&Edge::new(NodeId(2), PortId(0), NodeId(3), PortId(0))));
    }

    #[test]
    fn multi_node_delete_single_step_undo() {
        use crate::dag::Edge;

        let mut dag = Dag::new();
        dag.add_node(NodeId(1), "Constant").unwrap();
        dag.add_node(NodeId(2), "Grade").unwrap();
        dag.connect_edge(Edge::new(NodeId(1), PortId(0), NodeId(2), PortId(0)))
            .unwrap();

        // Delete both nodes in a single Batch.
        let batch = UndoableCommand::from_vec(vec![
            dag.removal_command(NodeId(2)).unwrap(),
            dag.removal_command(NodeId(1)).unwrap(),
        ])
        .expect("batch should be created");

        assert!(dag.apply_command(batch.clone()).is_ok());
        assert!(dag.node(NodeId(1)).is_none());
        assert!(dag.node(NodeId(2)).is_none());
        assert_eq!(dag.edge_count(), 0);

        // Undo once restores both nodes and the edge.
        dag.apply_command(batch.inverse())
            .expect("undo should work");
        assert!(dag.node(NodeId(1)).is_some());
        assert!(dag.node(NodeId(2)).is_some());
        assert_eq!(dag.edge_count(), 1);
        assert!(
            dag.edges()
                .any(|e| *e == Edge::new(NodeId(1), PortId(0), NodeId(2), PortId(0)))
        );

        // Redo once removes both again.
        dag.apply_command(batch.clone()).expect("redo should work");
        assert!(dag.node(NodeId(1)).is_none());
        assert!(dag.node(NodeId(2)).is_none());
        assert_eq!(dag.edge_count(), 0);

        // Undo once more restores again.
        dag.apply_command(batch.inverse())
            .expect("undo should work");
        assert!(dag.node(NodeId(1)).is_some());
        assert!(dag.node(NodeId(2)).is_some());
        assert_eq!(dag.edge_count(), 1);
    }

    #[test]
    fn group_drag_single_step_undo() {
        use crate::UndoStack;

        let mut dag = Dag::new();
        dag.add_node_at(NodeId(1), "Constant", 10.0, 20.0).unwrap();
        dag.add_node_at(NodeId(2), "Grade", 100.0, 200.0).unwrap();

        let mut undo = UndoStack::new();

        // Push 4 consecutive Batch group-move commands for [1, 2].
        for i in 0..4 {
            let dx = (i + 1) as f32 * 10.0;
            let dy = (i + 1) as f32 * 5.0;
            let batch = UndoableCommand::from_vec(vec![
                UndoableCommand::MoveNode {
                    id: NodeId(1),
                    from_x: 10.0,
                    from_y: 20.0,
                    to_x: 10.0 + dx,
                    to_y: 20.0 + dy,
                },
                UndoableCommand::MoveNode {
                    id: NodeId(2),
                    from_x: 100.0,
                    from_y: 200.0,
                    to_x: 100.0 + dx,
                    to_y: 200.0 + dy,
                },
            ])
            .expect("batch should be created");
            assert!(dag.apply_command(batch.clone()).is_ok());
            undo.push(batch);
        }

        // All batches should coalesce into one undo step.
        assert!(undo.can_undo());
        assert!(!undo.can_redo());

        // Undo once should move both nodes back to initial positions.
        let undone = undo.undo().expect("undo should work");
        assert!(matches!(undone, UndoableCommand::Batch(_)));
        dag.undo_command(&undone).expect("apply undo should work");
        assert_eq!(dag.node(NodeId(1)).unwrap().x, 10.0);
        assert_eq!(dag.node(NodeId(1)).unwrap().y, 20.0);
        assert_eq!(dag.node(NodeId(2)).unwrap().x, 100.0);
        assert_eq!(dag.node(NodeId(2)).unwrap().y, 200.0);
        assert!(!undo.can_undo(), "the drag must undo in one step");
    }

    #[test]
    fn time_bounded_coalescing_break() {
        let mut stack = UndoStack::new();
        stack.break_coalescing();

        stack.push(UndoableCommand::SetKnob {
            node: NodeId(1),
            knob: "translate".to_string(),
            value: KnobValue::Color([1.0, 2.0, 0.0, 1.0]),
            previous: KnobValue::Color([0.0, 0.0, 0.0, 1.0]),
        });
        stack.break_coalescing();
        stack.push(UndoableCommand::SetKnob {
            node: NodeId(1),
            knob: "translate".to_string(),
            value: KnobValue::Color([3.0, 4.0, 0.0, 1.0]),
            previous: KnobValue::Color([1.0, 2.0, 0.0, 1.0]),
        });

        // Two SetKnobs separated by break_coalescing() should be two distinct steps.
        assert!(stack.can_undo());
        let first = stack.undo().expect("first undo");
        match first {
            UndoableCommand::SetKnob {
                value, previous, ..
            } => {
                assert_eq!(
                    value,
                    KnobValue::Color([3.0, 4.0, 0.0, 1.0]),
                    "first undo should return the most recent value"
                );
                assert_eq!(previous, KnobValue::Color([1.0, 2.0, 0.0, 1.0]),);
            }
            other => panic!("expected SetKnob, got {other:?}"),
        }
        assert!(stack.can_undo(), "second undo step should remain");
    }

    #[test]
    fn greedy_dual_size_cache_evicts_cheap_entries_before_expensive_ones() {
        /// Cartridge that sleeps so its measured evaluation cost is high.
        struct ExpensiveNode;

        impl NodeTrait for ExpensiveNode {
            fn evaluate(
                &self,
                _ctx: &EvalContext,
                _inputs: &[Packet],
            ) -> Result<Packet, NodeError> {
                std::thread::sleep(std::time::Duration::from_millis(5));
                let mut packet = Packet::new();
                packet.insert(42u32);
                Ok(packet)
            }

            fn serialize_to_tcl(&self) -> String {
                "ExpensiveNode {}".to_string()
            }
        }

        /// Instant cartridge that echoes its tag into the packet.
        struct CheapNode(u32);

        impl NodeTrait for CheapNode {
            fn evaluate(
                &self,
                _ctx: &EvalContext,
                _inputs: &[Packet],
            ) -> Result<Packet, NodeError> {
                let mut packet = Packet::new();
                packet.insert(self.0);
                Ok(packet)
            }

            fn serialize_to_tcl(&self) -> String {
                "CheapNode {}".to_string()
            }
        }

        let mut dag = Dag::new();
        dag.set_max_cache_entries(2);
        dag.add_node_with_implementation(NodeId(1), "Expensive", Arc::new(ExpensiveNode))
            .unwrap();
        dag.add_node_with_implementation(NodeId(2), "CheapA", Arc::new(CheapNode(1)))
            .unwrap();
        dag.add_node_with_implementation(NodeId(3), "CheapB", Arc::new(CheapNode(2)))
            .unwrap();

        let ctx = EvalContext::new();
        let governor = MemoryGovernor::new(usize::MAX);
        let epoch = RenderEpoch::new();
        let target_epoch = epoch.bump();

        // Populate the cache: one expensive entry (~5 ms) plus two cheap ones.
        dag.evaluate_pull(NodeId(1), &ctx, &governor, &epoch, target_epoch)
            .unwrap();
        dag.evaluate_pull(NodeId(2), &ctx, &governor, &epoch, target_epoch)
            .unwrap();
        dag.evaluate_pull(NodeId(3), &ctx, &governor, &epoch, target_epoch)
            .unwrap();

        assert_eq!(
            dag.cache_len(),
            2,
            "the bounded cache holds at most 2 entries"
        );

        // The cheap entry inserted second must have been evicted first:
        // GreedyDual-Size always picks the lowest-priority (cheapest) entry.
        let cheap_a_hash = dag.compute_op_hash(NodeId(2), &ctx).unwrap();
        assert!(
            !dag.cache().contains_key(&cheap_a_hash),
            "cheap entry should be evicted before the expensive one"
        );

        // The expensive entry survives and is served from cache on re-pull.
        let expensive_hash = dag.compute_op_hash(NodeId(1), &ctx).unwrap();
        assert!(
            dag.cache().contains_key(&expensive_hash),
            "expensive entry must remain cached"
        );
        let packet = dag
            .evaluate_pull(NodeId(1), &ctx, &governor, &epoch, target_epoch)
            .unwrap();
        assert_eq!(packet.get::<u32>(), Some(&42));
    }

    #[test]
    fn dag_cache_evicts_by_byte_budget_and_prefers_high_cost_per_byte_entries() {
        /// Test node that stamps a byte estimate and can sleep to look costly.
        struct SizedCostNode {
            bytes: usize,
            sleep_ms: u64,
            tag: u32,
        }

        impl NodeTrait for SizedCostNode {
            fn evaluate(
                &self,
                _ctx: &EvalContext,
                _inputs: &[Packet],
            ) -> Result<Packet, NodeError> {
                if self.sleep_ms > 0 {
                    std::thread::sleep(std::time::Duration::from_millis(self.sleep_ms));
                }
                let mut packet = Packet::new();
                packet.insert(self.tag);
                packet.set_estimated_bytes(self.bytes);
                Ok(packet)
            }

            fn serialize_to_tcl(&self) -> String {
                format!("SizedCostNode {}", self.tag)
            }
        }

        let mut dag = Dag::new();
        dag.set_max_cache_bytes(4096);
        dag.add_node_with_implementation(
            NodeId(1),
            "LargeCheap",
            Arc::new(SizedCostNode {
                bytes: 4096,
                sleep_ms: 0,
                tag: 1,
            }),
        )
        .unwrap();
        dag.add_node_with_implementation(
            NodeId(2),
            "SmallExpensive",
            Arc::new(SizedCostNode {
                bytes: 512,
                sleep_ms: 5,
                tag: 2,
            }),
        )
        .unwrap();
        dag.connect_edge(Edge::new(NodeId(1), PortId(0), NodeId(2), PortId(0)))
            .unwrap();

        let ctx = EvalContext::new();
        let governor = MemoryGovernor::new(usize::MAX);
        let epoch = RenderEpoch::new();
        let target_epoch = epoch.bump();

        // Pull the large-cheap node first so its entry occupies the budget.
        let large = dag
            .evaluate_pull(NodeId(1), &ctx, &governor, &epoch, target_epoch)
            .unwrap();
        assert_eq!(large.estimated_bytes(), 4096);
        assert_eq!(dag.cached_bytes(), 4096);

        // Node 2 needs 512 more bytes, so the byte budget must evict the
        // large-cheap entry rather than the compact-expensive one.
        let small = dag
            .evaluate_pull(NodeId(2), &ctx, &governor, &epoch, target_epoch)
            .unwrap();
        assert_eq!(small.estimated_bytes(), 512);
        assert_eq!(small.get::<u32>(), Some(&2));
        assert!(dag.cached_bytes() <= dag.max_cache_bytes());
        assert_eq!(dag.cached_bytes(), 512);

        let large_hash = dag.compute_op_hash(NodeId(1), &ctx).unwrap();
        let small_hash = dag.compute_op_hash(NodeId(2), &ctx).unwrap();
        assert!(
            !dag.cache().contains_key(&large_hash),
            "large-cheap entry should be evicted before the compact-expensive one"
        );
        assert!(
            dag.cache().contains_key(&small_hash),
            "compact-expensive entry should survive"
        );

        // Node 2 is downstream of Node 1, so invalidating Node 1 drops it and
        // its bytes from the accounting.
        dag.invalidate_downstream(NodeId(1));
        assert_eq!(dag.cached_bytes(), 0);
        assert_eq!(dag.cache_len(), 0);

        // `clear_cache` also resets the byte accounting.
        dag.evaluate_pull(NodeId(2), &ctx, &governor, &epoch, target_epoch)
            .unwrap();
        assert!(dag.cached_bytes() > 0);
        dag.clear_cache();
        assert_eq!(dag.cached_bytes(), 0);
        assert_eq!(dag.cache_len(), 0);
    }

    #[test]
    fn dag_cache_skips_oversized_packet_without_flushing_existing_cache() {
        /// Test node that stamps a byte estimate into its packet.
        struct SizedNode {
            bytes: usize,
            tag: u32,
        }

        impl NodeTrait for SizedNode {
            fn evaluate(
                &self,
                _ctx: &EvalContext,
                _inputs: &[Packet],
            ) -> Result<Packet, NodeError> {
                let mut packet = Packet::new();
                packet.insert(self.tag);
                packet.set_estimated_bytes(self.bytes);
                Ok(packet)
            }

            fn serialize_to_tcl(&self) -> String {
                format!("SizedNode {}", self.tag)
            }
        }

        let mut dag = Dag::new();
        dag.set_max_cache_bytes(1024);
        dag.add_node_with_implementation(
            NodeId(1),
            "Small",
            Arc::new(SizedNode { bytes: 256, tag: 1 }),
        )
        .unwrap();
        dag.add_node_with_implementation(
            NodeId(2),
            "Oversized",
            Arc::new(SizedNode {
                bytes: 8192,
                tag: 2,
            }),
        )
        .unwrap();

        let ctx = EvalContext::new();
        let governor = MemoryGovernor::new(usize::MAX);
        let epoch = RenderEpoch::new();
        let target_epoch = epoch.bump();

        dag.evaluate_pull(NodeId(1), &ctx, &governor, &epoch, target_epoch)
            .unwrap();
        let small_hash = dag.compute_op_hash(NodeId(1), &ctx).unwrap();
        assert!(dag.cache().contains_key(&small_hash));
        assert_eq!(dag.cached_bytes(), 256);

        // The oversized node still returns its packet, but skips admission
        // instead of flushing the one useful entry.
        let oversized = dag
            .evaluate_pull(NodeId(2), &ctx, &governor, &epoch, target_epoch)
            .unwrap();
        assert_eq!(oversized.estimated_bytes(), 8192);
        assert_eq!(oversized.get::<u32>(), Some(&2));

        assert!(
            dag.cache().contains_key(&small_hash),
            "existing cache must survive an oversized admission"
        );
        assert_eq!(dag.cached_bytes(), 256);
        assert_eq!(dag.cache_len(), 1);
    }

    #[test]
    fn upstream_inputs_skips_unselected_branch_and_shifts_time_in_dag() {
        use std::sync::Mutex;

        struct TimeRecordingNode {
            seen: Arc<Mutex<Vec<f64>>>,
        }

        impl NodeTrait for TimeRecordingNode {
            fn evaluate(&self, ctx: &EvalContext, _inputs: &[Packet]) -> Result<Packet, NodeError> {
                let time = ctx
                    .time()
                    .ok_or_else(|| NodeError::Other("missing time".to_string()))?;
                self.seen.lock().unwrap().push(time);
                let mut packet = Packet::new();
                packet.insert(time);
                Ok(packet)
            }

            fn serialize_to_tcl(&self) -> String {
                "TimeRecordingNode {}".to_string()
            }
        }

        /// Pulls only `PortId(1)` and rewrites its time to 15.0, like a
        /// `TimeOffset` feeding a `Switch`'s selected input.
        struct SelectPort1Node;

        impl NodeTrait for SelectPort1Node {
            fn evaluate(&self, _ctx: &EvalContext, inputs: &[Packet]) -> Result<Packet, NodeError> {
                inputs.get(1).cloned().ok_or(NodeError::MissingInput("A"))
            }

            fn upstream_inputs(
                &self,
                ctx: &EvalContext,
                connected_ports: &[PortId],
            ) -> Vec<(PortId, EvalContext)> {
                if !connected_ports.contains(&PortId(1)) {
                    return Vec::new();
                }
                let mut shifted = ctx.clone();
                shifted.insert(Time(15.0));
                vec![(PortId(1), shifted)]
            }

            fn serialize_to_tcl(&self) -> String {
                "SelectPort1Node {}".to_string()
            }
        }

        let seen = Arc::new(Mutex::new(Vec::new()));
        let mut dag = Dag::new();
        dag.add_node_with_implementation(NodeId(1), "Panicking", Arc::new(PanickingNode))
            .unwrap();
        dag.add_node_with_implementation(
            NodeId(2),
            "TimeRecorder",
            Arc::new(TimeRecordingNode {
                seen: Arc::clone(&seen),
            }),
        )
        .unwrap();
        dag.add_node_with_implementation(NodeId(3), "Switch", Arc::new(SelectPort1Node))
            .unwrap();

        dag.connect_edge(Edge::new(NodeId(1), PortId(0), NodeId(3), PortId(0)))
            .unwrap();
        dag.connect_edge(Edge::new(NodeId(2), PortId(0), NodeId(3), PortId(1)))
            .unwrap();

        let mut ctx = EvalContext::new();
        ctx.insert(Time(20.0));
        let governor = MemoryGovernor::new(usize::MAX);
        let epoch = RenderEpoch::new();
        let target_epoch = epoch.bump();

        let packet = dag
            .evaluate_pull(NodeId(3), &ctx, &governor, &epoch, target_epoch)
            .expect("only the requested PortId(1) branch may be pulled");

        assert_eq!(
            packet.get::<f64>(),
            Some(&15.0),
            "the selected input's packet must come from the shifted context"
        );
        assert_eq!(
            *seen.lock().unwrap(),
            vec![15.0],
            "PortId(1) must see the shifted frame, and the panicking PortId(0) must never run"
        );
        assert_eq!(
            dag.node(NodeId(1)).and_then(|node| node.crashed.as_deref()),
            None,
            "the unselected branch must not be evaluated"
        );
    }

    /// A cartridge that reserves `bytes` from the governor and keeps the
    /// permit alive inside the returned packet (so a cached entry holds RAM).
    struct PermitNode {
        bytes: usize,
    }

    impl NodeTrait for PermitNode {
        fn evaluate(&self, ctx: &EvalContext, _inputs: &[Packet]) -> Result<Packet, NodeError> {
            let governor = ctx
                .governor()
                .ok_or_else(|| NodeError::Other("governor was not injected".to_string()))?;
            let permit = governor.request_permit(self.bytes)?;
            let mut packet = Packet::new();
            packet.insert(Arc::new(permit));
            // Dropping `permit` here does NOT release the bytes: the cloned
            // `Arc` stored in the packet keeps the `MemoryPermit` alive until
            // the cache entry is dropped.
            Ok(packet)
        }

        fn serialize_to_tcl(&self) -> String {
            "PermitNode {}".to_string()
        }
    }

    #[test]
    fn cooperative_eviction_frees_cached_permits_under_tight_cap() {
        // Tight cap: fits two 700-byte permits (1400 bytes) with room to spare
        // under the 75% pre-eviction threshold (1536 of 2048), but not three.
        let governor = MemoryGovernor::new(2048);
        let mut ctx = EvalContext::new();
        ctx.insert(governor.clone());
        let epoch = RenderEpoch::new();
        let target_epoch = epoch.bump();

        let mut dag = Dag::new();
        dag.add_node_with_implementation(NodeId(1), "PermitA", Arc::new(PermitNode { bytes: 700 }))
            .unwrap();
        dag.set_knob(NodeId(1), "seed", KnobValue::Float(1.0))
            .unwrap();
        dag.add_node_with_implementation(NodeId(2), "PermitB", Arc::new(PermitNode { bytes: 700 }))
            .unwrap();
        dag.set_knob(NodeId(2), "seed", KnobValue::Float(2.0))
            .unwrap();
        dag.add_node_with_implementation(NodeId(3), "PermitC", Arc::new(PermitNode { bytes: 700 }))
            .unwrap();
        dag.set_knob(NodeId(3), "seed", KnobValue::Float(3.0))
            .unwrap();

        // Cache A and B: both permits held (1400 bytes), under the eviction
        // threshold so both stay cached.
        dag.evaluate_pull(NodeId(1), &ctx, &governor, &epoch, target_epoch)
            .unwrap();
        dag.evaluate_pull(NodeId(2), &ctx, &governor, &epoch, target_epoch)
            .unwrap();
        assert_eq!(dag.cache_len(), 2);

        // Pulling C needs a 700-byte permit but only 648 are available. Without
        // cooperative eviction this would be a hard MemoryExceeded error.
        let result = dag.evaluate_pull(NodeId(3), &ctx, &governor, &epoch, target_epoch);
        assert!(
            result.is_ok(),
            "cooperative eviction must free a cached permit so C can allocate, got {result:?}"
        );
        // A was evicted to make room for C: cache holds B and C.
        assert_eq!(dag.cache_len(), 2);
    }

    struct KnobEchoNode;

    impl NodeTrait for KnobEchoNode {
        fn evaluate(&self, ctx: &EvalContext, _inputs: &[Packet]) -> Result<Packet, NodeError> {
            let value = ctx
                .knobs()
                .and_then(|knobs| knobs.get("gain"))
                .and_then(|value| match value {
                    KnobValue::Float(value) => Some(*value),
                    _ => None,
                })
                .unwrap_or(-1.0);
            let mut packet = Packet::new();
            packet.insert(value);
            Ok(packet)
        }

        fn serialize_to_tcl(&self) -> String {
            "KnobEchoNode {}".to_string()
        }
    }

    #[test]
    fn live_expressions_evaluate_all_knob_types_and_cross_node_references() {
        let mut dag = Dag::new();
        dag.add_node(NodeId(1), "Grade").unwrap();
        dag.add_node(NodeId(2), "Source").unwrap();
        dag.set_knob(NodeId(1), "mix", KnobValue::Float(0.5))
            .unwrap();
        dag.set_knob(NodeId(1), "count", KnobValue::Int(2)).unwrap();
        dag.set_knob(NodeId(1), "flag", KnobValue::Bool(false))
            .unwrap();
        dag.set_knob(NodeId(1), "tint", KnobValue::Color([0.1, 0.2, 0.3, 1.0]))
            .unwrap();
        dag.set_knob(NodeId(1), "label", KnobValue::Text("old".to_string()))
            .unwrap();
        dag.set_knob(NodeId(2), "gain", KnobValue::Float(3.0))
            .unwrap();

        dag.set_knob_expression(
            NodeId(1),
            "mix",
            Some("clamp([value Source2.gain] * 0.25, 0, 1)".to_string()),
        )
        .unwrap();
        dag.set_knob_expression(NodeId(1), "count", Some("frame / 10".to_string()))
            .unwrap();
        dag.set_knob_expression(
            NodeId(1),
            "flag",
            Some("[value Grade1.mix] > 0.5 ? 1 : 0".to_string()),
        )
        .unwrap();
        dag.set_knob_expression(NodeId(1), "tint", Some("[value Source2.gain]".to_string()))
            .unwrap();
        dag.set_knob_expression(
            NodeId(1),
            "label",
            Some("frame=[frame] gain=[value Source2.gain]".to_string()),
        )
        .unwrap();

        let mut ctx = EvalContext::new();
        ctx.insert(Time(42.0));
        let knobs = dag.resolve_node_knobs(NodeId(1), &ctx).unwrap();
        assert_eq!(knobs.get("mix"), Some(&KnobValue::Float(0.75)));
        assert_eq!(knobs.get("count"), Some(&KnobValue::Int(4)));
        assert_eq!(knobs.get("flag"), Some(&KnobValue::Bool(true)));
        assert_eq!(
            knobs.get("tint"),
            Some(&KnobValue::Color([3.0, 3.0, 3.0, 3.0]))
        );
        assert_eq!(
            knobs.get("label"),
            Some(&KnobValue::Text("frame=42 gain=3".to_string()))
        );

        dag.set_knob(NodeId(2), "gain", KnobValue::Float(5.0))
            .unwrap();
        let mut ctx = EvalContext::new();
        ctx.insert(Time(1.0));
        let knobs = dag.resolve_node_knobs(NodeId(1), &ctx).unwrap();
        assert_eq!(knobs.get("mix"), Some(&KnobValue::Float(1.0)));
        assert_eq!(knobs.get("count"), Some(&KnobValue::Int(0)));
        assert_eq!(knobs.get("flag"), Some(&KnobValue::Bool(true)));
        assert_eq!(
            knobs.get("tint"),
            Some(&KnobValue::Color([5.0, 5.0, 5.0, 5.0]))
        );
        assert_eq!(
            knobs.get("label"),
            Some(&KnobValue::Text("frame=1 gain=5".to_string()))
        );
    }

    #[test]
    fn linked_clones_inherit_root_state_and_preserve_their_own_names() {
        let mut dag = Dag::new();
        dag.add_node(NodeId(1), "Grade").unwrap();
        dag.add_node(NodeId(2), "Grade").unwrap();
        dag.add_node(NodeId(3), "Grade").unwrap();
        dag.set_knob(NodeId(1), "name", KnobValue::Text("RootName".to_string()))
            .unwrap();
        dag.set_knob(NodeId(2), "name", KnobValue::Text("CloneName".to_string()))
            .unwrap();
        dag.set_knob(NodeId(3), "name", KnobValue::Text("GrandClone".to_string()))
            .unwrap();
        dag.set_knob(NodeId(1), "gain", KnobValue::Float(2.0))
            .unwrap();
        dag.set_knob(NodeId(1), "mix", KnobValue::Float(0.5))
            .unwrap();
        dag.set_knob(NodeId(2), "gain", KnobValue::Float(99.0))
            .unwrap();

        dag.set_clone_source(NodeId(2), Some(NodeId(1))).unwrap();
        dag.set_clone_source(NodeId(3), Some(NodeId(2))).unwrap();
        assert_eq!(dag.resolve_clone_root(NodeId(3)).unwrap(), NodeId(1));

        let ctx = EvalContext::new();
        let clone_knobs = dag.resolve_node_knobs(NodeId(2), &ctx).unwrap();
        assert_eq!(
            clone_knobs.get("gain"),
            Some(&KnobValue::Float(2.0)),
            "clone inherits the root's current knob value"
        );
        assert_eq!(
            clone_knobs.get("name"),
            Some(&KnobValue::Text("CloneName".to_string()))
        );
        let grand_knobs = dag.resolve_node_knobs(NodeId(3), &ctx).unwrap();
        assert_eq!(grand_knobs.get("gain"), Some(&KnobValue::Float(2.0)));
        assert_eq!(
            grand_knobs.get("name"),
            Some(&KnobValue::Text("GrandClone".to_string()))
        );

        dag.set_knob(NodeId(1), "gain", KnobValue::Float(3.0))
            .unwrap();
        let clone_knobs = dag.resolve_node_knobs(NodeId(2), &ctx).unwrap();
        assert_eq!(clone_knobs.get("gain"), Some(&KnobValue::Float(3.0)));

        dag.set_knob(NodeId(2), "gain", KnobValue::Float(4.0))
            .unwrap();
        assert_eq!(
            dag.node(NodeId(1)).unwrap().knobs.get("gain"),
            Some(&KnobValue::Float(4.0)),
            "editing a linked clone writes through to the root"
        );
        let clone_knobs = dag.resolve_node_knobs(NodeId(2), &ctx).unwrap();
        assert_eq!(clone_knobs.get("gain"), Some(&KnobValue::Float(4.0)));
        let grand_knobs = dag.resolve_node_knobs(NodeId(3), &ctx).unwrap();
        assert_eq!(grand_knobs.get("gain"), Some(&KnobValue::Float(4.0)));

        dag.set_knob(
            NodeId(2),
            "name",
            KnobValue::Text("RenamedClone".to_string()),
        )
        .unwrap();
        assert_eq!(
            dag.resolve_node_knobs(NodeId(2), &ctx).unwrap().get("name"),
            Some(&KnobValue::Text("RenamedClone".to_string()))
        );
        assert_eq!(
            dag.resolve_node_knobs(NodeId(1), &ctx).unwrap().get("name"),
            Some(&KnobValue::Text("RootName".to_string())),
            "a clone's private name never overwrites the root name"
        );
        assert_eq!(
            dag.resolve_node_knobs(NodeId(3), &ctx).unwrap().get("name"),
            Some(&KnobValue::Text("GrandClone".to_string()))
        );

        dag.set_knob_expression(NodeId(2), "mix", Some("gain + 0.25".to_string()))
            .unwrap();
        let clone_knobs = dag.resolve_node_knobs(NodeId(2), &ctx).unwrap();
        assert_eq!(clone_knobs.get("mix"), Some(&KnobValue::Float(4.25)));
        assert_eq!(
            dag.node(NodeId(1)).unwrap().expressions.get("mix"),
            Some(&"gain + 0.25".to_string()),
            "clone expression edits also belong to the shared root"
        );
        assert_eq!(
            dag.resolve_node_knobs(NodeId(3), &ctx).unwrap().get("mix"),
            Some(&KnobValue::Float(4.25))
        );
        dag.set_knob_expression(NodeId(2), "mix", None).unwrap();
        assert!(dag.node(NodeId(1)).unwrap().expressions.is_empty());

        let mut curve = AnimationCurve::new();
        curve.set_key(1.0, 2.0, crate::types::InterpMode::Linear);
        curve.set_key(3.0, 6.0, crate::types::InterpMode::Linear);
        dag.node_mut(NodeId(2))
            .unwrap()
            .curves
            .insert("gain".to_string(), vec![curve.clone()]);
        dag.apply_command(UndoableCommand::SetKnobCurve {
            node: NodeId(2),
            name: "gain".to_string(),
            curves: vec![curve],
            previous: Vec::new(),
        })
        .unwrap();
        assert!(dag.node(NodeId(1)).unwrap().curves.contains_key("gain"));
        let mut frame_ctx = EvalContext::new();
        frame_ctx.insert(Time(2.0));
        let animated = dag.resolve_node_knobs(NodeId(2), &frame_ctx).unwrap();
        assert_eq!(animated.get("gain"), Some(&KnobValue::Float(4.0)));
        let animated_root = dag.resolve_node_knobs(NodeId(1), &frame_ctx).unwrap();
        assert_eq!(animated_root.get("gain"), Some(&KnobValue::Float(4.0)));

        assert!(matches!(
            dag.set_clone_source(NodeId(1), Some(NodeId(3))),
            Err(NodeError::CycleDetected { .. })
        ));
        assert!(matches!(
            dag.set_clone_source(NodeId(1), Some(NodeId(1))),
            Err(NodeError::CycleDetected { .. })
        ));
        assert!(matches!(
            dag.set_clone_source(NodeId(1), Some(NodeId(99))),
            Err(NodeError::UnknownNode(99))
        ));
        assert!(matches!(
            dag.set_clone_source(NodeId(99), Some(NodeId(1))),
            Err(NodeError::UnknownNode(99))
        ));
    }

    #[test]
    fn expression_resolution_rejects_cycles_bad_syntax_and_unknown_references() {
        let mut dag = Dag::new();
        dag.add_node(NodeId(1), "Source").unwrap();
        dag.add_node(NodeId(2), "Sink").unwrap();
        dag.add_node(NodeId(3), "Other").unwrap();
        dag.set_knob(NodeId(1), "gain", KnobValue::Float(1.0))
            .unwrap();
        dag.set_knob(NodeId(2), "gain", KnobValue::Float(1.0))
            .unwrap();
        dag.set_knob(NodeId(3), "gain", KnobValue::Float(1.0))
            .unwrap();
        let ctx = EvalContext::new();

        dag.set_knob_expression(NodeId(3), "gain", Some("1 +".to_string()))
            .unwrap();
        assert!(matches!(
            dag.resolve_node_knobs(NodeId(3), &ctx),
            Err(NodeError::InvalidKnob { .. })
        ));

        dag.set_knob_expression(NodeId(3), "ghost", Some("1".to_string()))
            .unwrap();
        assert!(matches!(
            dag.resolve_node_knobs(NodeId(3), &ctx),
            Err(NodeError::InvalidKnob { ref knob, .. }) if knob == "ghost"
        ));
        dag.set_knob_expression(NodeId(3), "ghost", None).unwrap();

        dag.set_knob_expression(NodeId(3), "gain", Some("[value Nope.gain]".to_string()))
            .unwrap();
        assert!(matches!(
            dag.resolve_node_knobs(NodeId(3), &ctx),
            Err(NodeError::InvalidKnob { ref reason, .. }) if reason.contains("unknown node")
        ));

        dag.set_knob_expression(
            NodeId(3),
            "gain",
            Some("[value Source1.missing]".to_string()),
        )
        .unwrap();
        assert!(matches!(
            dag.resolve_node_knobs(NodeId(3), &ctx),
            Err(NodeError::InvalidKnob { ref reason, .. }) if reason.contains("no knob")
        ));

        dag.set_knob_expression(NodeId(3), "gain", Some("[value Other3.gain]".to_string()))
            .unwrap();
        assert!(matches!(
            dag.resolve_node_knobs(NodeId(3), &ctx),
            Err(NodeError::InvalidKnob { ref reason, .. }) if reason.contains("circular")
        ));

        assert!(
            dag.set_knob_expression(NodeId(5), "gain", Some("1".to_string()))
                .is_err()
        );
        dag.add_node(NodeId(5), "Other").unwrap();
        dag.set_knob(NodeId(5), "gain", KnobValue::Float(1.0))
            .unwrap();
        dag.set_knob_expression(NodeId(5), "gain", Some("[value Other5.gain]".to_string()))
            .unwrap();
        assert!(matches!(
            dag.resolve_node_knobs(NodeId(5), &ctx),
            Err(NodeError::InvalidKnob { ref reason, .. }) if reason.contains("circular")
        ));

        dag.set_knob_expression(NodeId(1), "gain", None).unwrap();
        dag.set_knob_expression(NodeId(2), "gain", None).unwrap();
        dag.set_knob_expression(NodeId(3), "gain", None).unwrap();
        dag.set_knob_expression(NodeId(1), "gain", Some("[value Sink2.gain]".to_string()))
            .unwrap();
        dag.set_knob_expression(NodeId(2), "gain", Some("[value Source1.gain]".to_string()))
            .unwrap();
        assert!(matches!(
            dag.resolve_node_knobs(NodeId(1), &ctx),
            Err(NodeError::InvalidKnob { ref reason, .. }) if reason.contains("circular")
        ));

        let mut corrupted = Dag::new();
        corrupted.add_node(NodeId(1), "Source").unwrap();
        corrupted.add_node(NodeId(2), "Source").unwrap();
        corrupted.node_mut(NodeId(1)).unwrap().clone_source = Some(NodeId(2));
        corrupted.node_mut(NodeId(2)).unwrap().clone_source = Some(NodeId(1));
        assert!(matches!(
            corrupted.resolve_clone_root(NodeId(1)),
            Err(NodeError::CycleDetected { .. })
        ));
    }

    #[test]
    fn expression_and_clone_state_survive_snapshots_undo_and_redo() {
        let mut dag = Dag::new();
        dag.add_node(NodeId(1), "Source").unwrap();
        dag.add_node(NodeId(2), "Grade").unwrap();
        dag.set_knob(NodeId(1), "gain", KnobValue::Float(2.0))
            .unwrap();
        dag.set_knob(NodeId(2), "gain", KnobValue::Float(1.0))
            .unwrap();
        dag.set_knob_expression(NodeId(1), "mix", Some("gain * 2".to_string()))
            .unwrap();
        dag.set_clone_source(NodeId(2), Some(NodeId(1))).unwrap();

        let applied = dag
            .apply_command(UndoableCommand::SetKnobExpression {
                node: NodeId(1),
                knob: "mix".to_string(),
                expression: Some("gain * 3".to_string()),
                previous: None,
            })
            .unwrap();
        assert!(matches!(
            &applied,
            UndoableCommand::SetKnobExpression {
                previous: Some(previous),
                ..
            } if previous == "gain * 2"
        ));
        assert_eq!(
            dag.node(NodeId(1)).unwrap().expressions.get("mix"),
            Some(&"gain * 3".to_string())
        );
        dag.undo_command(&applied).unwrap();
        assert_eq!(
            dag.node(NodeId(1)).unwrap().expressions.get("mix"),
            Some(&"gain * 2".to_string())
        );
        dag.apply_command(applied.clone()).unwrap();
        assert_eq!(
            dag.node(NodeId(1)).unwrap().expressions.get("mix"),
            Some(&"gain * 3".to_string())
        );

        let unlink = dag
            .apply_command(UndoableCommand::SetCloneSource {
                node: NodeId(2),
                source: None,
                previous: None,
            })
            .unwrap();
        assert!(matches!(
            &unlink,
            UndoableCommand::SetCloneSource {
                previous: Some(NodeId(1)),
                ..
            }
        ));
        assert_eq!(dag.node(NodeId(2)).unwrap().clone_source, None);
        dag.undo_command(&unlink).unwrap();
        assert_eq!(dag.node(NodeId(2)).unwrap().clone_source, Some(NodeId(1)));

        let snapshot = dag.snapshot_node(NodeId(2)).unwrap();
        assert_eq!(snapshot.clone_source, Some(NodeId(1)));
        let removed = dag.removal_command(NodeId(2)).unwrap();
        match &removed {
            UndoableCommand::RemoveNode {
                expressions,
                clone_source,
                ..
            } => {
                assert!(expressions.is_empty());
                assert_eq!(*clone_source, Some(NodeId(1)));
            }
            other => panic!("expected RemoveNode, got {other:?}"),
        }
        dag.apply_command(removed.clone()).unwrap();
        assert!(dag.node(NodeId(2)).is_none());
        let restored = dag.apply_command(removed.inverse()).unwrap();
        assert_eq!(dag.node(NodeId(2)).unwrap().clone_source, Some(NodeId(1)));
        match restored {
            UndoableCommand::RestoreNode {
                expressions,
                clone_source,
                ..
            } => {
                assert!(expressions.is_empty());
                assert_eq!(clone_source, Some(NodeId(1)));
            }
            other => panic!("expected RestoreNode, got {other:?}"),
        }

        dag.set_knob_expression(NodeId(2), "gain", Some("4".to_string()))
            .unwrap();
        let snapshot = dag.snapshot_node(NodeId(2)).unwrap();
        assert_eq!(snapshot.expressions.get("gain"), Some(&"4".to_string()));
        let removed = dag.removal_command(NodeId(2)).unwrap();
        dag.apply_command(removed.clone()).unwrap();
        dag.apply_command(removed.inverse()).unwrap();
        assert_eq!(
            dag.node(NodeId(2)).unwrap().expressions.get("gain"),
            Some(&"4".to_string())
        );
    }

    #[test]
    fn export_emits_documented_expression_and_clone_grammar_without_touching_legacy() {
        let mut dag = Dag::new();
        dag.add_node_at(NodeId(1), "Source", 0.0, 0.0).unwrap();
        dag.set_knob(NodeId(1), "gain", KnobValue::Float(1.0))
            .unwrap();
        dag.set_knob(NodeId(1), "label", KnobValue::Text("old".to_string()))
            .unwrap();
        dag.set_knob_expression(NodeId(1), "gain", Some("frame * 2".to_string()))
            .unwrap();
        dag.set_knob_expression(NodeId(1), "label", Some("frame_[frame]".to_string()))
            .unwrap();
        dag.add_node_at(NodeId(2), "Grade", 100.0, 0.0).unwrap();
        dag.set_clone_source(NodeId(2), Some(NodeId(1))).unwrap();

        let text = dag.export_to_tcl();
        assert!(
            text.contains(
                " gain {{frame * 2}}
"
            ),
            "numeric expression grammar missing: {text}"
        );
        assert!(
            text.contains(
                " label {{=frame_[frame]}}
"
            ),
            "text expression grammar missing: {text}"
        );
        assert!(
            text.contains(
                " tanova_clone $N1
"
            ),
            "clone link missing: {text}"
        );

        let mut ordered = Dag::new();
        ordered.add_node(NodeId(1), "Grade").unwrap();
        ordered.add_node(NodeId(2), "Source").unwrap();
        ordered
            .set_clone_source(NodeId(1), Some(NodeId(2)))
            .unwrap();
        let text = ordered.export_to_tcl();
        let source_at = text.find("Source {").unwrap();
        let clone_at = text.find("Grade {").unwrap();
        assert!(source_at < clone_at, "source must precede clone: {text}");
        assert!(
            text.contains(
                " tanova_clone $N1
"
            ),
            "{text}"
        );

        let mut legacy = Dag::new();
        legacy.add_node(NodeId(1), "Grade").unwrap();
        legacy
            .set_knob(NodeId(1), "gain", KnobValue::Float(2.0))
            .unwrap();
        let text = legacy.export_to_tcl();
        assert!(!text.contains("{{"), "{text}");
        assert!(!text.contains("tanova_clone"), "{text}");
    }

    #[test]
    fn cache_invalidation_covers_roots_clones_expression_readers_and_downstream() {
        let governor = MemoryGovernor::new(usize::MAX);
        let epoch = RenderEpoch::new();
        let target_epoch = epoch.bump();
        let mut ctx = EvalContext::new();
        ctx.insert(Time(1.0));

        let mut dag = Dag::new();
        dag.add_node(NodeId(1), "Source").unwrap();
        dag.set_knob(NodeId(1), "gain", KnobValue::Float(2.0))
            .unwrap();
        dag.add_node(NodeId(2), "Sink").unwrap();
        dag.set_knob(NodeId(2), "seed", KnobValue::Float(0.0))
            .unwrap();
        dag.set_knob_expression(
            NodeId(2),
            "seed",
            Some("[value Source1.gain] * 2".to_string()),
        )
        .unwrap();
        dag.add_node(NodeId(3), "Grade").unwrap();
        dag.set_clone_source(NodeId(3), Some(NodeId(1))).unwrap();
        dag.add_node(NodeId(4), "Viewer").unwrap();
        dag.connect_edge(Edge::new(NodeId(2), PortId(0), NodeId(4), PortId(0)))
            .unwrap();
        dag.add_node(NodeId(5), "Unrelated").unwrap();

        for id in [1, 2, 3, 4, 5] {
            dag.evaluate_pull(NodeId(id), &ctx, &governor, &epoch, target_epoch)
                .unwrap();
        }
        let mut frame_ctx = EvalContext::new();
        frame_ctx.insert(Time(2.0));
        dag.evaluate_pull(NodeId(2), &frame_ctx, &governor, &epoch, target_epoch)
            .unwrap();
        assert!(dag.cache_len() >= 6);

        dag.set_knob(NodeId(1), "gain", KnobValue::Float(3.0))
            .unwrap();
        dag.invalidate_downstream(NodeId(1));
        assert_eq!(dag.cache_len(), 1);
        assert!(dag.cache().values().all(|entry| entry.node_id == NodeId(5)));

        dag.evaluate_pull(NodeId(2), &ctx, &governor, &epoch, target_epoch)
            .unwrap();
        let before = dag.cache_len();
        dag.set_knob_expression(NodeId(2), "seed", Some("1".to_string()))
            .unwrap();
        assert_eq!(dag.cache_len(), before - 1);
    }

    #[test]
    fn pull_applies_live_expressions_and_clone_inheritance_to_cartridges() {
        let governor = MemoryGovernor::new(usize::MAX);
        let epoch = RenderEpoch::new();
        let target_epoch = epoch.bump();
        let mut ctx = EvalContext::new();
        ctx.insert(Time(3.0));

        let mut dag = Dag::new();
        dag.add_node_with_implementation(NodeId(1), "KnobEcho", Arc::new(KnobEchoNode))
            .unwrap();
        dag.set_knob(NodeId(1), "mix", KnobValue::Float(0.5))
            .unwrap();
        dag.set_knob(NodeId(1), "name", KnobValue::Text("Root".to_string()))
            .unwrap();
        dag.set_knob(NodeId(1), "gain", KnobValue::Float(0.0))
            .unwrap();
        dag.set_knob_expression(NodeId(1), "gain", Some("mix * 2 + frame".to_string()))
            .unwrap();
        dag.add_node_with_implementation(NodeId(2), "KnobEcho", Arc::new(KnobEchoNode))
            .unwrap();
        dag.set_knob(NodeId(2), "name", KnobValue::Text("Clone".to_string()))
            .unwrap();
        dag.set_clone_source(NodeId(2), Some(NodeId(1))).unwrap();

        let root_packet = dag
            .evaluate_pull(NodeId(1), &ctx, &governor, &epoch, target_epoch)
            .unwrap();
        assert_eq!(root_packet.get::<f64>().copied(), Some(4.0));
        let clone_packet = dag
            .evaluate_pull(NodeId(2), &ctx, &governor, &epoch, target_epoch)
            .unwrap();
        assert_eq!(clone_packet.get::<f64>().copied(), Some(4.0));

        dag.set_knob(NodeId(1), "mix", KnobValue::Float(1.0))
            .unwrap();
        dag.invalidate_downstream(NodeId(1));
        let updated = dag
            .evaluate_pull(NodeId(2), &ctx, &governor, &epoch, target_epoch)
            .unwrap();
        assert_eq!(updated.get::<f64>().copied(), Some(5.0));
    }

    #[test]
    fn export_to_tcl_stays_schema_1_for_standard_graph_and_upgrades_to_schema_2_with_features() {
        use crate::types::{AnimationCurve, InterpMode};

        // --- Standard graph: Constant -> Grade(channels="rgb") -> Viewer ---
        let mut dag = Dag::new();
        dag.add_node(NodeId(1), "Constant").unwrap();
        dag.add_node(NodeId(2), "Grade").unwrap();
        dag.add_node(NodeId(3), "Viewer").unwrap();
        dag.set_knob(NodeId(2), "channels", KnobValue::Text("rgb".to_string()))
            .unwrap();

        let tcl = dag.export_to_tcl();
        assert!(
            tcl.contains("# tanova_schema 1\n"),
            "standard graph must export schema 1: {tcl}"
        );
        assert!(
            !tcl.contains("# tanova_features"),
            "standard graph must not emit features: {tcl}"
        );

        // --- Grade channels = "rgba" upgrades to schema 2 ---
        dag.set_knob(NodeId(2), "channels", KnobValue::Text("rgba".to_string()))
            .unwrap();

        let tcl = dag.export_to_tcl();
        assert!(
            tcl.contains("# tanova_schema 2\n"),
            "rgba Grade must export schema 2: {tcl}"
        );
        assert!(
            tcl.contains("# tanova_features grade_channels\n"),
            "rgba Grade must emit grade_channels feature: {tcl}"
        );

        // --- Case-insensitive "ALPHA" also upgrades ---
        dag.set_knob(NodeId(2), "channels", KnobValue::Text("ALPHA".to_string()))
            .unwrap();

        let tcl = dag.export_to_tcl();
        assert!(
            tcl.contains("# tanova_schema 2\n"),
            "ALPHA Grade must export schema 2: {tcl}"
        );
        assert!(
            tcl.contains("# tanova_features grade_channels\n"),
            "ALPHA Grade must emit grade_channels feature: {tcl}"
        );

        // --- Adding a weighted Bezier key adds weighted_bezier, sorted ---
        let mut curve = AnimationCurve::new();
        curve.set_key(1.0, 0.0, InterpMode::Smooth);
        curve.set_key(10.0, 1.0, InterpMode::Smooth);
        assert!(curve.set_key_weights(0, None, Some(0.75)));
        dag.nodes
            .get_mut(&NodeId(2))
            .unwrap()
            .curves
            .entry("mix".to_string())
            .or_default()
            .push(curve);

        let tcl = dag.export_to_tcl();
        assert!(
            tcl.contains("# tanova_schema 2\n"),
            "weighted curve must export schema 2: {tcl}"
        );
        let features_line = tcl
            .lines()
            .find(|line| line.starts_with("# tanova_features "))
            .expect("features line must exist");
        assert_eq!(
            features_line, "# tanova_features grade_channels weighted_bezier",
            "feature tokens must be sorted and space-separated: {features_line}"
        );

        // --- Removing both features reverts to schema 1 ---
        dag.set_knob(NodeId(2), "channels", KnobValue::Text("rgb".to_string()))
            .unwrap();
        dag.nodes.get_mut(&NodeId(2)).unwrap().curves.clear();

        let tcl = dag.export_to_tcl();
        assert!(
            tcl.contains("# tanova_schema 1\n"),
            "removing features must revert to schema 1: {tcl}"
        );
        assert!(
            !tcl.contains("# tanova_features"),
            "removing features must drop the manifest: {tcl}"
        );
    }

    #[test]
    fn stale_splice_batch_with_missing_disconnect_rolls_back_atomically() {
        let mut dag = Dag::new();
        dag.add_node(NodeId(1), "Constant").unwrap();
        dag.add_node(NodeId(2), "Viewer").unwrap();
        dag.add_node(NodeId(3), "Blur").unwrap();
        // Live DAG has #3 -> #2 (NOT #1 -> #2).
        dag.connect_edge(Edge::new(NodeId(3), PortId(0), NodeId(2), PortId(0)))
            .unwrap();

        let stale_splice = UndoableCommand::Batch(vec![
            UndoableCommand::AddNode {
                id: NodeId(4),
                kind: "Grade".into(),
                x: 0.0,
                y: 80.0,
            },
            UndoableCommand::ConnectEdge {
                from_node: NodeId(1),
                from_port: PortId(0),
                to_node: NodeId(4),
                to_port: PortId(0),
            },
            UndoableCommand::DisconnectEdge {
                from_node: NodeId(1),
                from_port: PortId(0),
                to_node: NodeId(2),
                to_port: PortId(0),
            },
            UndoableCommand::ConnectEdge {
                from_node: NodeId(4),
                from_port: PortId(0),
                to_node: NodeId(2),
                to_port: PortId(0),
            },
        ]);

        assert!(
            dag.apply_command(stale_splice).is_err(),
            "stale splice referencing absent wire must be rejected"
        );
        assert!(
            dag.node(NodeId(4)).is_none(),
            "failed splice batch must roll back newly added node"
        );
        let edges: Vec<Edge> = dag.edges().copied().collect();
        assert_eq!(
            edges,
            vec![Edge::new(NodeId(3), PortId(0), NodeId(2), PortId(0))],
            "live wire into destination must stay untouched with no duplicate edge"
        );
    }

    #[test]
    fn required_project_features_emits_roto_paint_token() {
        let mut dag = Dag::new();
        dag.add_node(NodeId(1), "Constant").expect("constant");
        assert!(
            dag.required_project_features().is_empty(),
            "plain graph must have no features"
        );

        dag.add_node(NodeId(2), "RotoPaint").expect("roto paint");
        let features = dag.required_project_features();
        assert!(
            features.contains(&ProjectFeature::RotoPaint),
            "RotoPaint node must emit the roto_paint feature: {features:?}"
        );
        assert!(!features.contains(&ProjectFeature::GradeChannels));
        assert!(!features.contains(&ProjectFeature::WeightedBezier));
    }

    #[test]
    fn roto_paint_inherits_unset_extent_without_project_format() {
        let mut dag = Dag::new();
        // No project format is set.
        assert!(dag.project_format().is_none());

        dag.add_node(NodeId(1), "RotoPaint").expect("roto paint");
        let node = dag.node(NodeId(1)).expect("roto paint node");
        assert!(
            node.inherits_unset_extent,
            "RotoPaint must defer extent inheritance when no project format is set"
        );

        // Explicitly authored extents must not be deferred.
        dag.set_knob(NodeId(1), "format_width", KnobValue::Int(640))
            .expect("format_width");
        let node = dag.node(NodeId(1)).expect("roto paint node");
        assert!(
            !node.inherits_unset_extent,
            "authored format_width must cancel extent inheritance"
        );
    }

    #[test]
    fn roto_paint_export_emits_schema_2_feature_manifest() {
        let mut dag = Dag::new();
        dag.add_node(NodeId(1), "RotoPaint").expect("roto paint");
        let tcl = dag.export_to_tcl();
        assert!(
            tcl.contains("# tanova_schema 2"),
            "RotoPaint project must use schema 2: {tcl}"
        );
        assert!(
            tcl.contains("# tanova_features roto_paint"),
            "export must list the roto_paint feature: {tcl}"
        );
    }
}
