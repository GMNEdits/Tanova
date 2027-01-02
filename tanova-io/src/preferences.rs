//! Persistent workspace layout preferences.

use std::io;
use std::path::{Path, PathBuf};

macro_rules! preference_enum {
    ($name:ident { $default:ident => $first:literal $(, $variant:ident => $value:literal)* $(,)? }) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
        pub enum $name {
            #[default]
            $default,
            $($variant,)*
        }

        impl $name {
            fn as_str(self) -> &'static str {
                match self {
                    Self::$default => $first,
                    $(Self::$variant => $value,)*
                }
            }

            fn parse(value: &str) -> Option<Self> {
                match value {
                    $first => Some(Self::$default),
                    $($value => Some(Self::$variant),)*
                    _ => None,
                }
            }
        }
    };
}

preference_enum!(PropertiesStylePreset {
    FollowTheme => "follow_theme",
    Stack => "stack",
    Focus => "focus",
    Custom => "custom",
});
preference_enum!(PropertiesDockPosition {
    RightRail => "right_rail",
    BottomRight => "bottom_right",
});
preference_enum!(PropertiesCardMode {
    MultiCardStack => "multi_card_stack",
    SingleActivePinned => "single_active_pinned",
});
preference_enum!(PropertiesKnobLayout {
    FlatList => "flat_list",
    ControlsSettingsTabs => "controls_settings_tabs",
});
preference_enum!(RotoWorkflowPreset {
    FollowTheme => "follow_theme",
    MergeBranch => "merge_branch",
    DirectMaskPin => "direct_mask_pin",
});
preference_enum!(AnimationKeymapPreset {
    FollowTheme => "follow_theme",
    Standard => "standard",
    Spline => "spline",
});

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolvedPropertiesLayout {
    pub dock_position: PropertiesDockPosition,
    pub card_mode: PropertiesCardMode,
    pub max_open_cards: usize,
    pub knob_layout: PropertiesKnobLayout,
    pub fusion_flat_chrome: bool,
    pub hide_empty_viewer_cards: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkspacePreferences {
    pub style_preset: PropertiesStylePreset,
    pub dock_position: PropertiesDockPosition,
    pub card_mode: PropertiesCardMode,
    pub max_open_cards: usize,
    pub knob_layout: PropertiesKnobLayout,
    pub fusion_flat_chrome: bool,
    pub hide_empty_viewer_cards: bool,
    pub roto_workflow: RotoWorkflowPreset,
    pub animation_keymap: AnimationKeymapPreset,
}

impl Default for WorkspacePreferences {
    fn default() -> Self {
        Self {
            style_preset: PropertiesStylePreset::FollowTheme,
            dock_position: PropertiesDockPosition::RightRail,
            card_mode: PropertiesCardMode::MultiCardStack,
            max_open_cards: 3,
            knob_layout: PropertiesKnobLayout::FlatList,
            fusion_flat_chrome: false,
            hide_empty_viewer_cards: true,
            roto_workflow: RotoWorkflowPreset::FollowTheme,
            animation_keymap: AnimationKeymapPreset::FollowTheme,
        }
    }
}

impl WorkspacePreferences {
    pub fn resolve_roto_workflow(&self, is_midnight_theme: bool) -> RotoWorkflowPreset {
        match self.roto_workflow {
            RotoWorkflowPreset::FollowTheme => {
                if is_midnight_theme {
                    RotoWorkflowPreset::DirectMaskPin
                } else {
                    RotoWorkflowPreset::MergeBranch
                }
            }
            explicit => explicit,
        }
    }

    pub fn resolve_animation_keymap(&self, is_midnight_theme: bool) -> AnimationKeymapPreset {
        match self.animation_keymap {
            AnimationKeymapPreset::FollowTheme => {
                if is_midnight_theme {
                    AnimationKeymapPreset::Spline
                } else {
                    AnimationKeymapPreset::Standard
                }
            }
            explicit => explicit,
        }
    }

    pub fn resolve(&self, is_midnight_theme: bool) -> ResolvedPropertiesLayout {
        let values = match self.style_preset {
            PropertiesStylePreset::FollowTheme => Self::preset_values(is_midnight_theme),
            PropertiesStylePreset::Stack => Self::preset_values(false),
            PropertiesStylePreset::Focus => Self::preset_values(true),
            PropertiesStylePreset::Custom => *self,
        };
        ResolvedPropertiesLayout {
            dock_position: values.dock_position,
            card_mode: values.card_mode,
            max_open_cards: values.max_open_cards.clamp(1, 5),
            knob_layout: values.knob_layout,
            fusion_flat_chrome: values.fusion_flat_chrome,
            hide_empty_viewer_cards: values.hide_empty_viewer_cards,
        }
    }

    fn preset_values(focus: bool) -> Self {
        if focus {
            Self {
                card_mode: PropertiesCardMode::SingleActivePinned,
                knob_layout: PropertiesKnobLayout::ControlsSettingsTabs,
                fusion_flat_chrome: true,
                ..Self::default()
            }
        } else {
            Self::default()
        }
    }

    pub fn apply_preset(&mut self, preset: PropertiesStylePreset) {
        let roto_workflow = self.roto_workflow;
        let animation_keymap = self.animation_keymap;
        match preset {
            PropertiesStylePreset::Stack => *self = Self::preset_values(false),
            PropertiesStylePreset::Focus => *self = Self::preset_values(true),
            _ => {}
        }
        self.style_preset = preset;
        self.roto_workflow = roto_workflow;
        self.animation_keymap = animation_keymap;
    }

    pub fn customize_from(&mut self, is_midnight_theme: bool) {
        let layout = self.resolve(is_midnight_theme);
        *self = Self {
            style_preset: PropertiesStylePreset::Custom,
            dock_position: layout.dock_position,
            card_mode: layout.card_mode,
            max_open_cards: layout.max_open_cards,
            knob_layout: layout.knob_layout,
            fusion_flat_chrome: layout.fusion_flat_chrome,
            hide_empty_viewer_cards: layout.hide_empty_viewer_cards,
            roto_workflow: self.roto_workflow,
            animation_keymap: self.animation_keymap,
        };
    }

    pub fn load_from_file(path: &Path) -> Self {
        let mut prefs = Self::default();
        let Ok(contents) = std::fs::read_to_string(path) else {
            return prefs;
        };
        for (key, value) in contents.lines().filter_map(|line| line.split_once('=')) {
            let value = value.trim();
            match key.trim() {
                "style_preset" => {
                    prefs.style_preset = match value {
                        "nuke_natron" => PropertiesStylePreset::Stack,
                        "fusion" => PropertiesStylePreset::Focus,
                        _ => PropertiesStylePreset::parse(value).unwrap_or(prefs.style_preset),
                    };
                }
                "dock_position" => {
                    prefs.dock_position =
                        PropertiesDockPosition::parse(value).unwrap_or(prefs.dock_position);
                }
                "card_mode" => {
                    prefs.card_mode = PropertiesCardMode::parse(value).unwrap_or(prefs.card_mode);
                }
                "max_open_cards" => {
                    if let Ok(count) = value.parse::<i64>() {
                        prefs.max_open_cards = count.clamp(1, 5) as usize;
                    }
                }
                "knob_layout" => {
                    prefs.knob_layout =
                        PropertiesKnobLayout::parse(value).unwrap_or(prefs.knob_layout);
                }
                "fusion_flat_chrome" => {
                    prefs.fusion_flat_chrome = value.parse().unwrap_or(prefs.fusion_flat_chrome);
                }
                "hide_empty_viewer_cards" => {
                    prefs.hide_empty_viewer_cards =
                        value.parse().unwrap_or(prefs.hide_empty_viewer_cards);
                }
                "roto_workflow" => {
                    prefs.roto_workflow =
                        RotoWorkflowPreset::parse(value).unwrap_or(prefs.roto_workflow);
                }
                "animation_keymap" => {
                    prefs.animation_keymap =
                        AnimationKeymapPreset::parse(value).unwrap_or(prefs.animation_keymap);
                }
                _ => {}
            }
        }
        prefs
    }

    pub fn save_to_file(&self, path: &Path) -> io::Result<()> {
        let contents = format!(
            "# tanova_preferences 1\nstyle_preset={}\ndock_position={}\ncard_mode={}\nmax_open_cards={}\nknob_layout={}\nfusion_flat_chrome={}\nhide_empty_viewer_cards={}\nroto_workflow={}\nanimation_keymap={}\n",
            self.style_preset.as_str(),
            self.dock_position.as_str(),
            self.card_mode.as_str(),
            self.max_open_cards.clamp(1, 5),
            self.knob_layout.as_str(),
            self.fusion_flat_chrome,
            self.hide_empty_viewer_cards,
            self.roto_workflow.as_str(),
            self.animation_keymap.as_str(),
        );
        tanova_kernel::bus::atomic_write_string(path, &contents)
    }
}

pub fn default_workspace_preferences_path() -> Option<PathBuf> {
    crate::recent::default_data_dir().map(|dir| dir.join("workspace_preferences.txt"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preferences_follow_theme_resolves_stack_for_classic_and_focus_for_midnight_and_supports_overrides()
     {
        let mut prefs = WorkspacePreferences::default();
        let nuke = prefs.resolve(false);
        let fusion = prefs.resolve(true);
        assert_eq!(nuke.card_mode, PropertiesCardMode::MultiCardStack);
        assert_eq!(nuke.knob_layout, PropertiesKnobLayout::FlatList);
        assert!(!nuke.fusion_flat_chrome);
        assert_eq!(fusion.card_mode, PropertiesCardMode::SingleActivePinned);
        assert_eq!(
            fusion.knob_layout,
            PropertiesKnobLayout::ControlsSettingsTabs
        );
        assert!(fusion.fusion_flat_chrome);
        for layout in [nuke, fusion] {
            assert_eq!(layout.dock_position, PropertiesDockPosition::RightRail);
            assert_eq!(layout.max_open_cards, 3);
            assert!(layout.hide_empty_viewer_cards);
        }
        prefs.apply_preset(PropertiesStylePreset::Focus);
        assert_eq!(prefs.resolve(false), fusion);
        assert_eq!(prefs.card_mode, fusion.card_mode);
        prefs.apply_preset(PropertiesStylePreset::Stack);
        assert_eq!(prefs.resolve(true), nuke);
        prefs.apply_preset(PropertiesStylePreset::FollowTheme);
        prefs.customize_from(true);
        prefs.hide_empty_viewer_cards = false;
        assert_eq!(prefs.style_preset, PropertiesStylePreset::Custom);
        assert_eq!(
            prefs.resolve(false),
            ResolvedPropertiesLayout {
                hide_empty_viewer_cards: false,
                ..fusion
            }
        );
    }

    #[test]
    fn preferences_round_trip_atomically_to_disk_and_ignore_corrupt_lines() -> io::Result<()> {
        let dir = std::env::temp_dir().join(format!(
            "tanova-workspace-preferences-{}",
            std::process::id()
        ));
        let path = dir.join("workspace_preferences.txt");
        let mut prefs = WorkspacePreferences::default();
        assert_eq!(WorkspacePreferences::load_from_file(&path), prefs);
        prefs.save_to_file(&path)?;
        prefs.customize_from(true);
        prefs.dock_position = PropertiesDockPosition::BottomRight;
        prefs.max_open_cards = 5;
        prefs.save_to_file(&path)?;
        assert_eq!(WorkspacePreferences::load_from_file(&path), prefs);
        assert_eq!(std::fs::read_dir(&dir)?.count(), 1);
        for (count, expected) in [("-2", 1), ("99", 5), ("broken", 3)] {
            std::fs::write(
                &path,
                format!(
                    "broken line\nunknown=abc\nstyle_preset=bogus\nfusion_flat_chrome=oops\nmax_open_cards={count}\n"
                ),
            )?;
            assert_eq!(
                WorkspacePreferences::load_from_file(&path),
                WorkspacePreferences {
                    max_open_cards: expected,
                    ..WorkspacePreferences::default()
                }
            );
        }
        for (legacy, preset, current) in [
            ("nuke_natron", PropertiesStylePreset::Stack, "stack"),
            ("fusion", PropertiesStylePreset::Focus, "focus"),
        ] {
            std::fs::write(&path, format!("style_preset={legacy}\n"))?;
            let prefs = WorkspacePreferences::load_from_file(&path);
            assert_eq!(prefs.style_preset, preset);
            prefs.save_to_file(&path)?;
            assert!(std::fs::read_to_string(&path)?.contains(&format!("style_preset={current}\n")));
        }
        std::fs::write(&path, [0xff])?;
        assert_eq!(
            WorkspacePreferences::load_from_file(&path),
            WorkspacePreferences::default()
        );
        std::fs::remove_dir_all(dir)
    }

    #[test]
    fn roto_workflow_follow_theme_resolves_by_theme_and_explicit_overrides_apply_in_any_theme() {
        let mut prefs = WorkspacePreferences::default();
        assert_eq!(prefs.roto_workflow, RotoWorkflowPreset::FollowTheme);
        assert_eq!(
            prefs.resolve_roto_workflow(false),
            RotoWorkflowPreset::MergeBranch
        );
        assert_eq!(
            prefs.resolve_roto_workflow(true),
            RotoWorkflowPreset::DirectMaskPin
        );
        prefs.roto_workflow = RotoWorkflowPreset::DirectMaskPin;
        assert_eq!(
            prefs.resolve_roto_workflow(false),
            RotoWorkflowPreset::DirectMaskPin
        );
        assert_eq!(
            prefs.resolve_roto_workflow(true),
            RotoWorkflowPreset::DirectMaskPin
        );
        prefs.roto_workflow = RotoWorkflowPreset::MergeBranch;
        assert_eq!(
            prefs.resolve_roto_workflow(false),
            RotoWorkflowPreset::MergeBranch
        );
        assert_eq!(
            prefs.resolve_roto_workflow(true),
            RotoWorkflowPreset::MergeBranch
        );
        assert_eq!(
            WorkspacePreferences::default().resolve_roto_workflow(false),
            RotoWorkflowPreset::MergeBranch
        );
    }

    #[test]
    fn roto_workflow_round_trips_and_defaults_cleanly_when_absent_or_unknown() -> io::Result<()> {
        let dir = std::env::temp_dir().join(format!(
            "tanova-roto-workflow-preferences-{}",
            std::process::id()
        ));
        let path = dir.join("workspace_preferences.txt");
        let mut prefs = WorkspacePreferences {
            roto_workflow: RotoWorkflowPreset::DirectMaskPin,
            ..WorkspacePreferences::default()
        };
        prefs.save_to_file(&path)?;
        let contents = std::fs::read_to_string(&path)?;
        assert!(contents.contains("roto_workflow=direct_mask_pin\n"));
        assert_eq!(WorkspacePreferences::load_from_file(&path), prefs);
        prefs.roto_workflow = RotoWorkflowPreset::MergeBranch;
        prefs.save_to_file(&path)?;
        assert_eq!(WorkspacePreferences::load_from_file(&path), prefs);

        std::fs::write(&path, "style_preset=stack\n")?;
        assert_eq!(
            WorkspacePreferences::load_from_file(&path).roto_workflow,
            RotoWorkflowPreset::FollowTheme
        );
        std::fs::write(&path, "roto_workflow=unknown_mode\n")?;
        assert_eq!(
            WorkspacePreferences::load_from_file(&path).roto_workflow,
            RotoWorkflowPreset::FollowTheme
        );
        std::fs::write(&path, "roto_workflow=follow_theme\n")?;
        prefs = WorkspacePreferences::load_from_file(&path);
        assert_eq!(prefs.roto_workflow, RotoWorkflowPreset::FollowTheme);
        assert_eq!(
            prefs.resolve_roto_workflow(false),
            RotoWorkflowPreset::MergeBranch
        );
        assert_eq!(
            prefs.resolve_roto_workflow(true),
            RotoWorkflowPreset::DirectMaskPin
        );
        std::fs::remove_dir_all(dir)
    }

    #[test]
    fn animation_keymap_preset_resolves_persists_and_survives_apply_preset_and_legacy_files()
    -> io::Result<()> {
        let dir = std::env::temp_dir().join(format!(
            "tanova-animation-keymap-preferences-{}",
            std::process::id()
        ));
        let path = dir.join("workspace_preferences.txt");
        let mut prefs = WorkspacePreferences::default();
        assert_eq!(prefs.animation_keymap, AnimationKeymapPreset::FollowTheme);
        assert_eq!(
            prefs.resolve_animation_keymap(false),
            AnimationKeymapPreset::Standard
        );
        assert_eq!(
            prefs.resolve_animation_keymap(true),
            AnimationKeymapPreset::Spline
        );

        prefs.animation_keymap = AnimationKeymapPreset::Spline;
        prefs.apply_preset(PropertiesStylePreset::Stack);
        assert_eq!(prefs.animation_keymap, AnimationKeymapPreset::Spline);
        prefs.apply_preset(PropertiesStylePreset::Focus);
        assert_eq!(prefs.animation_keymap, AnimationKeymapPreset::Spline);
        prefs.customize_from(true);
        assert_eq!(prefs.animation_keymap, AnimationKeymapPreset::Spline);
        assert_eq!(prefs.style_preset, PropertiesStylePreset::Custom);

        prefs.save_to_file(&path)?;
        let contents = std::fs::read_to_string(&path)?;
        assert!(contents.contains("animation_keymap=spline\n"));
        assert_eq!(WorkspacePreferences::load_from_file(&path), prefs);

        prefs.animation_keymap = AnimationKeymapPreset::Standard;
        prefs.save_to_file(&path)?;
        assert!(std::fs::read_to_string(&path)?.contains("animation_keymap=standard\n"));
        assert_eq!(
            WorkspacePreferences::load_from_file(&path).animation_keymap,
            AnimationKeymapPreset::Standard
        );

        std::fs::write(&path, "style_preset=stack\n")?;
        assert_eq!(
            WorkspacePreferences::load_from_file(&path).animation_keymap,
            AnimationKeymapPreset::FollowTheme
        );
        std::fs::write(&path, "animation_keymap=unknown_mode\n")?;
        assert_eq!(
            WorkspacePreferences::load_from_file(&path).animation_keymap,
            AnimationKeymapPreset::FollowTheme
        );
        std::fs::write(&path, "animation_keymap=follow_theme\n")?;
        let prefs = WorkspacePreferences::load_from_file(&path);
        assert_eq!(prefs.animation_keymap, AnimationKeymapPreset::FollowTheme);
        assert_eq!(
            prefs.resolve_animation_keymap(false),
            AnimationKeymapPreset::Standard
        );
        assert_eq!(
            prefs.resolve_animation_keymap(true),
            AnimationKeymapPreset::Spline
        );
        std::fs::remove_dir_all(dir)
    }
}
