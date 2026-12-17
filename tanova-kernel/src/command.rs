//! Reversible graph snapshots.
//!
//! `RemoveNode` is destructive: it drops the node, its edited knobs, and every
//! incident edge. To make `Ctrl+Z` exact, the command carries a full snapshot
//! captured at removal time. [`EdgeSnapshot`] is a plain value (it cannot borrow
//! from the DAG) and [`NodeSnapshot`] groups the node state with its wires.
//!
//! The kernel enriches UI-built commands from the live DAG before applying
//! them, so a stale UI mirror can never make undo lossy.

use crate::bus::{NodeId, PortId};
use crate::knobs::KnobTable;
use crate::types::AnimationCurve;
use std::collections::BTreeMap;

/// One connection captured at removal time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct EdgeSnapshot {
    /// Upstream node producing the data.
    pub from_node: NodeId,
    /// Output port on the upstream node.
    pub from_port: PortId,
    /// Downstream node consuming the data.
    pub to_node: NodeId,
    /// Input port on the downstream node.
    pub to_port: PortId,
}

impl EdgeSnapshot {
    /// Builds an edge snapshot.
    pub fn new(from_node: NodeId, from_port: PortId, to_node: NodeId, to_port: PortId) -> Self {
        Self {
            from_node,
            from_port,
            to_node,
            to_port,
        }
    }
}

/// Opaque TCL and declared input arity of a loaded Nuke Group.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupSource {
    /// Inner TCL, excluding the closing marker.
    pub raw_group_body: String,
    /// Declared arity, including disconnected inputs.
    pub input_count: usize,
}

/// Group state captured before a metadata edit so undo can restore it exactly.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GroupMetadata {
    pub raw_group_body: Option<String>,
    pub input_count: usize,
}

/// Everything needed to recreate a node exactly as it was.
#[derive(Debug, Clone, PartialEq)]
pub struct NodeSnapshot {
    /// Node identity.
    pub id: NodeId,
    /// Registered cartridge name.
    pub kind: String,
    /// Canvas-space X position.
    pub x: f32,
    /// Canvas-space Y position.
    pub y: f32,
    /// Whether the node was bypassed (`D` key) at capture time.
    ///
    /// Restoring this keeps a disabled node disabled through
    /// `Delete` + `Ctrl+Z` instead of silently re-enabling it.
    pub disabled: bool,
    /// Every knob value, including user edits.
    pub knobs: KnobTable,
    /// Every per-knob animation curve, including user edits.
    pub curves: BTreeMap<String, Vec<AnimationCurve>>,
    /// Per-knob expression source text, keyed by knob name.
    pub expressions: BTreeMap<String, String>,
    /// Linked clone source, when this node inherits its root's knobs.
    pub clone_source: Option<NodeId>,
    /// Every incoming and outgoing edge.
    pub edges: Vec<EdgeSnapshot>,
    /// Original Group source, when loaded from a script.
    pub group_source: Option<GroupSource>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edge_snapshots_compare_by_value() {
        let edge = EdgeSnapshot::new(NodeId(1), PortId(0), NodeId(2), PortId(3));
        assert_eq!(
            edge,
            EdgeSnapshot::new(NodeId(1), PortId(0), NodeId(2), PortId(3))
        );
        assert_ne!(
            edge,
            EdgeSnapshot::new(NodeId(1), PortId(0), NodeId(2), PortId(0))
        );
    }
}
