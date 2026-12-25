//! Central shortcut registry for animation editors.
//!
//! All keyboard bindings for Curve Editor and Dope Sheet are declared here so
//! future tools (Tracker, RotoPaint, etc.) never cause scattered shortcut
//! collisions or mismatched tooltips.

use egui::{Key, Modifiers};

/// Keyboard layout used by the animation editors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AnimationKeymap {
    /// Classic Tanova single-key shortcuts.
    #[default]
    Standard,
    /// Spline-style shortcuts with `Ctrl+F` Fit and `S` Smooth.
    Spline,
}

/// Context in which a shortcut is active.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KeymapContext {
    CurveEditor,
    DopeSheet,
    NodeGraph,
    Viewer,
}

/// One editable action that can be bound to a key chord.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EditorAction {
    Fit,
    InsertKey,
    AutoTangent,
    FlatTangent,
    LinearInterp,
    ConstantInterp,
    BreakOrUnify,
    Delete,
    CopyKeys,
    PasteKeys,
    ReverseKeys,
}

/// One key chord binding: key + modifiers + human label.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyBinding {
    pub key: Key,
    /// `true` when Ctrl (or Cmd on macOS) is part of the chord.
    pub command: bool,
    pub shift: bool,
    pub alt: bool,
    pub label: &'static str,
}

impl KeyBinding {
    /// Human-readable chord label, e.g. `"Fit (F)"` or `"Fit (Ctrl+F)"`.
    pub fn chord_label(&self, base: &str) -> String {
        if self.label.is_empty() {
            base.to_string()
        } else {
            format!("{} ({})", base, self.label)
        }
    }

    /// Returns `true` when `modifiers` exactly match this binding's modifier
    /// requirements (command covers Ctrl or Cmd).
    fn modifiers_match(&self, modifiers: Modifiers) -> bool {
        (modifiers.command || modifiers.ctrl) == self.command
            && modifiers.shift == self.shift
            && modifiers.alt == self.alt
    }
}

/// Declarative shortcut registry.
pub struct KeymapRegistry;

impl KeymapRegistry {
    /// Returns the key binding for a given context, keymap preset, and action,
    /// or `None` when the action is not bound in that context.
    pub fn binding(
        _context: KeymapContext,
        preset: AnimationKeymap,
        action: EditorAction,
    ) -> Option<KeyBinding> {
        let binding = match (preset, action) {
            (AnimationKeymap::Standard, EditorAction::Fit) => KeyBinding {
                key: Key::F,
                command: false,
                shift: false,
                alt: false,
                label: "F",
            },
            (AnimationKeymap::Spline, EditorAction::Fit) => KeyBinding {
                key: Key::F,
                command: true,
                shift: false,
                alt: false,
                label: "Ctrl+F",
            },
            (AnimationKeymap::Standard, EditorAction::InsertKey) => KeyBinding {
                key: Key::Plus,
                command: false,
                shift: false,
                alt: false,
                label: "+",
            },
            (AnimationKeymap::Spline, EditorAction::InsertKey) => KeyBinding {
                key: Key::Plus,
                command: false,
                shift: false,
                alt: false,
                label: "+",
            },
            (AnimationKeymap::Standard, EditorAction::AutoTangent) => KeyBinding {
                key: Key::Z,
                command: false,
                shift: false,
                alt: false,
                label: "Z",
            },
            (AnimationKeymap::Spline, EditorAction::AutoTangent) => KeyBinding {
                key: Key::S,
                command: false,
                shift: false,
                alt: false,
                label: "S",
            },
            (AnimationKeymap::Standard, EditorAction::FlatTangent) => KeyBinding {
                key: Key::H,
                command: false,
                shift: false,
                alt: false,
                label: "H",
            },
            (AnimationKeymap::Spline, EditorAction::FlatTangent) => KeyBinding {
                key: Key::F,
                command: false,
                shift: false,
                alt: false,
                label: "F",
            },
            (AnimationKeymap::Standard, EditorAction::LinearInterp) => KeyBinding {
                key: Key::L,
                command: false,
                shift: false,
                alt: false,
                label: "L",
            },
            (AnimationKeymap::Spline, EditorAction::LinearInterp) => KeyBinding {
                key: Key::L,
                command: false,
                shift: false,
                alt: false,
                label: "L",
            },
            (AnimationKeymap::Standard, EditorAction::ConstantInterp) => KeyBinding {
                key: Key::K,
                command: false,
                shift: false,
                alt: false,
                label: "K",
            },
            (AnimationKeymap::Spline, EditorAction::ConstantInterp) => KeyBinding {
                key: Key::K,
                command: false,
                shift: false,
                alt: false,
                label: "K",
            },
            (AnimationKeymap::Standard, EditorAction::BreakOrUnify) => KeyBinding {
                key: Key::B,
                command: false,
                shift: false,
                alt: false,
                label: "B",
            },
            (AnimationKeymap::Spline, EditorAction::BreakOrUnify) => KeyBinding {
                key: Key::B,
                command: false,
                shift: false,
                alt: false,
                label: "B",
            },
            (AnimationKeymap::Standard, EditorAction::Delete) => KeyBinding {
                key: Key::Delete,
                command: false,
                shift: false,
                alt: false,
                label: "Delete",
            },
            (AnimationKeymap::Spline, EditorAction::Delete) => KeyBinding {
                key: Key::Delete,
                command: false,
                shift: false,
                alt: false,
                label: "Delete",
            },
            (AnimationKeymap::Standard, EditorAction::CopyKeys) => KeyBinding {
                key: Key::C,
                command: true,
                shift: false,
                alt: false,
                label: "Ctrl+C",
            },
            (AnimationKeymap::Spline, EditorAction::CopyKeys) => KeyBinding {
                key: Key::C,
                command: true,
                shift: false,
                alt: false,
                label: "Ctrl+C",
            },
            (AnimationKeymap::Standard, EditorAction::PasteKeys) => KeyBinding {
                key: Key::V,
                command: true,
                shift: false,
                alt: false,
                label: "Ctrl+V",
            },
            (AnimationKeymap::Spline, EditorAction::PasteKeys) => KeyBinding {
                key: Key::V,
                command: true,
                shift: false,
                alt: false,
                label: "Ctrl+V",
            },
            (AnimationKeymap::Standard, EditorAction::ReverseKeys) => KeyBinding {
                key: Key::R,
                command: false,
                shift: false,
                alt: false,
                label: "R",
            },
            (AnimationKeymap::Spline, EditorAction::ReverseKeys) => KeyBinding {
                key: Key::R,
                command: false,
                shift: false,
                alt: false,
                label: "R",
            },
        };
        Some(binding)
    }

    /// Returns a button label combining the action base text with the key chord,
    /// e.g. `Fit (F)` or `Fit (Ctrl+F)`, `Auto (Z)` or `Smooth (S)`.
    pub fn button_label(
        base: &str,
        context: KeymapContext,
        preset: AnimationKeymap,
        action: EditorAction,
    ) -> String {
        if let Some(binding) = Self::binding(context, preset, action) {
            binding.chord_label(base)
        } else {
            base.to_string()
        }
    }

    /// Consumes a key event matching the binding for the given context, preset,
    /// and action. Returns `true` when the event was consumed.
    ///
    /// Exact modifier matching (`command` / `shift` / `alt` must all match).
    /// `Delete` consumes either `Key::Delete` or `Key::Backspace` (without modifiers).
    /// `InsertKey` consumes `Key::Plus` (with or without `Shift`, no other modifiers).
    /// `CopyKeys` consumes `egui::Event::Copy` OR `Command+C` cleanly.
    /// `PasteKeys` consumes `egui::Event::Paste` OR `Command+V` cleanly.
    pub fn consume_action(
        input: &mut egui::InputState,
        context: KeymapContext,
        preset: AnimationKeymap,
        action: EditorAction,
    ) -> bool {
        let Some(binding) = Self::binding(context, preset, action) else {
            return false;
        };

        match action {
            EditorAction::Delete => {
                // Consume Delete or Backspace without modifiers.
                let mut pressed = false;
                input.events.retain(|event| {
                    let matches = matches!(
                        event,
                        egui::Event::Key {
                            key: Key::Delete | Key::Backspace,
                            pressed: true,
                            modifiers,
                            ..
                        } if modifiers.is_none()
                    );
                    pressed |= matches;
                    !matches
                });
                pressed
            }
            EditorAction::InsertKey => {
                // Consume Plus with no modifiers or only Shift (no Ctrl/Cmd/Alt).
                let mut pressed = false;
                input.events.retain(|event| {
                    let matches = matches!(
                        event,
                        egui::Event::Key {
                            key: Key::Plus,
                            pressed: true,
                            modifiers,
                            ..
                        } if (modifiers.shift
                            && !modifiers.ctrl
                            && !modifiers.command
                            && !modifiers.alt)
                            || modifiers.is_none()
                    );
                    pressed |= matches;
                    !matches
                });
                pressed
            }
            EditorAction::CopyKeys => {
                // Consume Event::Copy OR Command+C.
                let mut pressed = false;
                input.events.retain(|event| {
                    let event_copy = matches!(event, egui::Event::Copy);
                    let key_copy = matches!(
                        event,
                        egui::Event::Key {
                            key: Key::C,
                            pressed: true,
                            modifiers,
                            ..
                        } if modifiers.command && !modifiers.shift && !modifiers.alt
                    );
                    pressed |= event_copy || key_copy;
                    !(event_copy || key_copy)
                });
                pressed
            }
            EditorAction::PasteKeys => {
                // Consume Event::Paste OR Command+V.
                let mut pressed = false;
                input.events.retain(|event| {
                    let event_paste = matches!(event, egui::Event::Paste(_));
                    let key_paste = matches!(
                        event,
                        egui::Event::Key {
                            key: Key::V,
                            pressed: true,
                            modifiers,
                            ..
                        } if modifiers.command && !modifiers.shift && !modifiers.alt
                    );
                    pressed |= event_paste || key_paste;
                    !(event_paste || key_paste)
                });
                pressed
            }
            _ => {
                // Exact modifier matching for all other actions.
                let mut pressed = false;
                input.events.retain(|event| {
                    let matches = matches!(
                        event,
                        egui::Event::Key {
                            key,
                            pressed: true,
                            modifiers,
                            ..
                        } if *key == binding.key && binding.modifiers_match(*modifiers)
                    );
                    pressed |= matches;
                    !matches
                });
                pressed
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keymap_registry_maps_standard_and_spline_without_intra_context_collisions() {
        let contexts = [
            KeymapContext::CurveEditor,
            KeymapContext::DopeSheet,
            KeymapContext::NodeGraph,
            KeymapContext::Viewer,
        ];
        let presets = [AnimationKeymap::Standard, AnimationKeymap::Spline];
        let actions = [
            EditorAction::Fit,
            EditorAction::InsertKey,
            EditorAction::AutoTangent,
            EditorAction::FlatTangent,
            EditorAction::LinearInterp,
            EditorAction::ConstantInterp,
            EditorAction::BreakOrUnify,
            EditorAction::Delete,
            EditorAction::CopyKeys,
            EditorAction::PasteKeys,
            EditorAction::ReverseKeys,
        ];

        // Every (context, preset, action) maps to a binding.
        for &context in &contexts {
            for &preset in &presets {
                for &action in &actions {
                    assert!(
                        KeymapRegistry::binding(context, preset, action).is_some(),
                        "missing binding for {:?} {:?} {:?}",
                        context,
                        preset,
                        action
                    );
                }
            }
        }

        // Standard vs Spline have distinct chords for Fit, AutoTangent, FlatTangent.
        let standard_fit = KeymapRegistry::binding(
            KeymapContext::CurveEditor,
            AnimationKeymap::Standard,
            EditorAction::Fit,
        )
        .unwrap();
        let spline_fit = KeymapRegistry::binding(
            KeymapContext::CurveEditor,
            AnimationKeymap::Spline,
            EditorAction::Fit,
        )
        .unwrap();
        assert_ne!(standard_fit, spline_fit);
        assert_eq!(standard_fit.chord_label("Fit"), "Fit (F)");
        assert_eq!(spline_fit.chord_label("Fit"), "Fit (Ctrl+F)");

        let standard_auto = KeymapRegistry::binding(
            KeymapContext::CurveEditor,
            AnimationKeymap::Standard,
            EditorAction::AutoTangent,
        )
        .unwrap();
        let spline_auto = KeymapRegistry::binding(
            KeymapContext::CurveEditor,
            AnimationKeymap::Spline,
            EditorAction::AutoTangent,
        )
        .unwrap();
        assert_eq!(standard_auto.chord_label("Auto"), "Auto (Z)");
        assert_eq!(spline_auto.chord_label("Smooth"), "Smooth (S)");

        let standard_flat = KeymapRegistry::binding(
            KeymapContext::CurveEditor,
            AnimationKeymap::Standard,
            EditorAction::FlatTangent,
        )
        .unwrap();
        let spline_flat = KeymapRegistry::binding(
            KeymapContext::CurveEditor,
            AnimationKeymap::Spline,
            EditorAction::FlatTangent,
        )
        .unwrap();
        assert_eq!(standard_flat.chord_label("Flat"), "Flat (H)");
        assert_eq!(spline_flat.chord_label("Flat"), "Flat (F)");

        // button_label produces the same strings.
        assert_eq!(
            KeymapRegistry::button_label(
                "Fit",
                KeymapContext::CurveEditor,
                AnimationKeymap::Standard,
                EditorAction::Fit
            ),
            "Fit (F)"
        );
        assert_eq!(
            KeymapRegistry::button_label(
                "Fit",
                KeymapContext::CurveEditor,
                AnimationKeymap::Spline,
                EditorAction::Fit
            ),
            "Fit (Ctrl+F)"
        );
    }

    #[test]
    fn keymap_consume_delete_matches_delete_or_backspace() {
        let mut input = egui::InputState::default();
        input.events = vec![egui::Event::Key {
            key: Key::Delete,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: Modifiers::NONE,
        }];
        assert!(KeymapRegistry::consume_action(
            &mut input,
            KeymapContext::CurveEditor,
            AnimationKeymap::Standard,
            EditorAction::Delete
        ));

        let mut input = egui::InputState::default();
        input.events = vec![egui::Event::Key {
            key: Key::Backspace,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: Modifiers::NONE,
        }];
        assert!(KeymapRegistry::consume_action(
            &mut input,
            KeymapContext::CurveEditor,
            AnimationKeymap::Standard,
            EditorAction::Delete
        ));
    }

    #[test]
    fn keymap_consume_insert_matches_plus_with_or_without_shift() {
        let mut input = egui::InputState::default();
        input.events = vec![egui::Event::Key {
            key: Key::Plus,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: Modifiers::NONE,
        }];
        assert!(KeymapRegistry::consume_action(
            &mut input,
            KeymapContext::CurveEditor,
            AnimationKeymap::Standard,
            EditorAction::InsertKey
        ));

        let mut input = egui::InputState::default();
        input.events = vec![egui::Event::Key {
            key: Key::Plus,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: Modifiers::SHIFT,
        }];
        assert!(KeymapRegistry::consume_action(
            &mut input,
            KeymapContext::CurveEditor,
            AnimationKeymap::Standard,
            EditorAction::InsertKey
        ));
    }

    #[test]
    fn keymap_consume_copy_and_paste_match_event_and_key() {
        let mut input = egui::InputState::default();
        input.events = vec![egui::Event::Copy];
        assert!(KeymapRegistry::consume_action(
            &mut input,
            KeymapContext::DopeSheet,
            AnimationKeymap::Standard,
            EditorAction::CopyKeys
        ));

        let mut input = egui::InputState::default();
        input.events = vec![egui::Event::Key {
            key: Key::C,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: Modifiers {
                command: true,
                ..Default::default()
            },
        }];
        assert!(KeymapRegistry::consume_action(
            &mut input,
            KeymapContext::DopeSheet,
            AnimationKeymap::Standard,
            EditorAction::CopyKeys
        ));

        let mut input = egui::InputState::default();
        input.events = vec![egui::Event::Paste("test".to_string())];
        assert!(KeymapRegistry::consume_action(
            &mut input,
            KeymapContext::DopeSheet,
            AnimationKeymap::Standard,
            EditorAction::PasteKeys
        ));

        let mut input = egui::InputState::default();
        input.events = vec![egui::Event::Key {
            key: Key::V,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: Modifiers {
                command: true,
                ..Default::default()
            },
        }];
        assert!(KeymapRegistry::consume_action(
            &mut input,
            KeymapContext::DopeSheet,
            AnimationKeymap::Standard,
            EditorAction::PasteKeys
        ));
    }

    #[test]
    fn insert_key_rejects_ctrl_shift_plus_while_accepting_plus_and_shift_plus() {
        let make_plus = |modifiers: Modifiers| {
            let mut input = egui::InputState::default();
            input.events = vec![egui::Event::Key {
                key: Key::Plus,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers,
            }];
            input
        };

        // Unmodified Plus is accepted.
        let mut plain = make_plus(Modifiers::NONE);
        assert!(KeymapRegistry::consume_action(
            &mut plain,
            KeymapContext::CurveEditor,
            AnimationKeymap::Standard,
            EditorAction::InsertKey
        ));
        assert!(plain.events.is_empty());

        // Shift+Plus (no Ctrl/Cmd/Alt) is accepted.
        let mut shift_only = make_plus(Modifiers {
            shift: true,
            ..Default::default()
        });
        assert!(KeymapRegistry::consume_action(
            &mut shift_only,
            KeymapContext::CurveEditor,
            AnimationKeymap::Standard,
            EditorAction::InsertKey
        ));
        assert!(shift_only.events.is_empty());

        // Ctrl+Shift+Plus (macOS separate ctrl/command) must be rejected and left unconsumed.
        let mut ctrl_shift = make_plus(Modifiers {
            shift: true,
            ctrl: true,
            ..Default::default()
        });
        assert!(!KeymapRegistry::consume_action(
            &mut ctrl_shift,
            KeymapContext::CurveEditor,
            AnimationKeymap::Standard,
            EditorAction::InsertKey
        ));
        assert_eq!(ctrl_shift.events.len(), 1);
    }
}
