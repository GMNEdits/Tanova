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
        }
    }
}

impl WorkspacePreferences {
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
        match preset {
            PropertiesStylePreset::Stack => *self = Self::preset_values(false),
            PropertiesStylePreset::Focus => *self = Self::preset_values(true),
            _ => {}
        }
        self.style_preset = preset;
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
                _ => {}
            }
        }
        prefs
    }

    pub fn save_to_file(&self, path: &Path) -> io::Result<()> {
        let contents = format!(
            "# tanova_preferences 1\nstyle_preset={}\ndock_position={}\ncard_mode={}\nmax_open_cards={}\nknob_layout={}\nfusion_flat_chrome={}\nhide_empty_viewer_cards={}\n",
            self.style_preset.as_str(),
            self.dock_position.as_str(),
            self.card_mode.as_str(),
            self.max_open_cards.clamp(1, 5),
            self.knob_layout.as_str(),
            self.fusion_flat_chrome,
            self.hide_empty_viewer_cards,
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
}
