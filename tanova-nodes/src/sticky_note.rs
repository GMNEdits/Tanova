//! `StickyNote`: a zero-input canvas annotation that never enters the image
//! pipeline. It carries an editable multi-line note, a tint preset, and a font
//! size so artists can keep shot context next to the graph.

use std::sync::Arc;

use tanova_kernel::{
    EvalContext, KnobTable, KnobValue, NodeCartridgeDescriptor, NodeError, NodeTrait, Packet,
};

use crate::util::{float_knob, text_knob};

/// Default knob values for a fresh [`StickyNoteNode`].
pub fn default_knobs() -> KnobTable {
    let mut knobs = KnobTable::with_capacity(3);
    knobs.insert("label", KnobValue::Text("Note".to_string()));
    knobs.insert("color", KnobValue::Text("amber".to_string()));
    knobs.insert("note_font_size", KnobValue::Float(13.0));
    knobs
}

/// A 0-input annotation card. It renders nothing into the pipeline; its only
/// purpose is keeping notes beside the graph.
#[derive(Debug, Clone)]
pub struct StickyNoteNode {
    knobs: KnobTable,
}

impl Default for StickyNoteNode {
    fn default() -> Self {
        Self {
            knobs: default_knobs(),
        }
    }
}

impl StickyNoteNode {
    /// Creates a note with default knobs.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a note over an existing knob table.
    pub fn from_knobs(knobs: KnobTable) -> Self {
        Self { knobs }
    }

    /// Borrows the note's knobs.
    pub fn knobs(&self) -> &KnobTable {
        &self.knobs
    }

    /// The note text (default `"Note"`).
    pub fn label(&self) -> String {
        text_knob(&self.knobs, "label", "Note")
    }

    /// The note's tint preset (default `"amber"`).
    pub fn color(&self) -> String {
        text_knob(&self.knobs, "color", "amber")
    }

    /// The note's font size (default `13.0`).
    pub fn note_font_size(&self) -> f32 {
        float_knob(&self.knobs, "note_font_size", 13.0)
    }
}

impl NodeTrait for StickyNoteNode {
    fn evaluate(&self, _ctx: &EvalContext, _inputs: &[Packet]) -> Result<Packet, NodeError> {
        // A note renders nothing into the pipeline; return an empty packet.
        Ok(Packet::new())
    }

    fn serialize_to_tcl(&self) -> String {
        format!(
            "StickyNote {{\n label \"{}\"\n color \"{}\"\n note_font_size {}\n}}",
            escape_tcl_text(&self.label()),
            escape_tcl_text(&self.color()),
            self.note_font_size(),
        )
    }
}

/// Escapes text for a double-quoted TCL string so multi-line notes survive a
/// `.tnv`/`.nk` round-trip.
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

fn factory() -> Arc<dyn NodeTrait> {
    Arc::new(StickyNoteNode::new())
}

inventory::submit! {
    NodeCartridgeDescriptor {
        kind: "StickyNote",
        default_knobs,
        factory,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sticky_note_default_knobs() {
        let node = StickyNoteNode::new();
        assert_eq!(node.label(), "Note");
        assert_eq!(node.color(), "amber");
        assert_eq!(node.note_font_size(), 13.0);
    }

    #[test]
    fn sticky_note_evaluate_returns_empty_packet() {
        let node = StickyNoteNode::new();
        let output = node.evaluate(&EvalContext::new(), &[]).unwrap();
        assert!(output.is_empty());
    }

    #[test]
    fn sticky_note_serializes_multiline_and_quoted_labels() {
        let mut knobs = default_knobs();
        knobs.insert(
            "label",
            KnobValue::Text("Line one\nLine \"two\"\tTabbed\\Slash".to_string()),
        );
        knobs.insert("color", KnobValue::Text("teal".to_string()));
        knobs.insert("note_font_size", KnobValue::Float(18.0));
        let text = StickyNoteNode::from_knobs(knobs).serialize_to_tcl();
        assert!(
            text.contains("label \"Line one\\nLine \\\"two\\\"\\tTabbed\\\\Slash\""),
            "{text}"
        );
        assert!(text.contains("color \"teal\""), "{text}");
        assert!(text.contains("note_font_size 18"), "{text}");
        assert!(!text.contains('\n') || text.lines().count() == 5, "{text}");
    }
}
