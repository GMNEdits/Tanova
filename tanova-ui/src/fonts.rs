//! Embedded IBM Plex studio typography.
//!
//! Tanova ships IBM Plex Sans and IBM Plex Mono (SIL Open Font License 1.1)
//! so the interface reads the same on every workstation. The fonts are
//! compiled into the binary, so there is no runtime file lookup and no
//! per-platform fallback drift.

use std::sync::Arc;

/// Family name used for semi-bold display text.
pub const SEMIBOLD_FAMILY: &str = "tanova_semibold";

const IBMPLEX_SANS_REGULAR: &[u8] = include_bytes!("../assets/fonts/IBMPlexSans-Regular.ttf");
const IBMPLEX_SANS_SEMIBOLD: &[u8] = include_bytes!("../assets/fonts/IBMPlexSans-SemiBold.ttf");
const IBMPLEX_MONO_REGULAR: &[u8] = include_bytes!("../assets/fonts/IBMPlexMono-Regular.ttf");

const SANS_REGULAR_KEY: &str = "ibm_plex_sans_regular";
const SANS_SEMIBOLD_KEY: &str = "ibm_plex_sans_semibold";
const MONO_REGULAR_KEY: &str = "ibm_plex_mono_regular";

/// Builds font definitions with IBM Plex prepended to the default fallbacks.
pub fn studio_font_definitions() -> egui::FontDefinitions {
    let mut definitions = egui::FontDefinitions::default();
    definitions.font_data.insert(
        SANS_REGULAR_KEY.to_owned(),
        Arc::new(egui::FontData::from_static(IBMPLEX_SANS_REGULAR)),
    );
    definitions.font_data.insert(
        SANS_SEMIBOLD_KEY.to_owned(),
        Arc::new(egui::FontData::from_static(IBMPLEX_SANS_SEMIBOLD)),
    );
    definitions.font_data.insert(
        MONO_REGULAR_KEY.to_owned(),
        Arc::new(egui::FontData::from_static(IBMPLEX_MONO_REGULAR)),
    );

    definitions
        .families
        .entry(egui::FontFamily::Proportional)
        .or_default()
        .insert(0, SANS_REGULAR_KEY.to_owned());
    definitions
        .families
        .entry(egui::FontFamily::Monospace)
        .or_default()
        .insert(0, MONO_REGULAR_KEY.to_owned());
    definitions.families.insert(
        egui::FontFamily::Name(Arc::from(SEMIBOLD_FAMILY)),
        vec![SANS_SEMIBOLD_KEY.to_owned(), SANS_REGULAR_KEY.to_owned()],
    );

    definitions
}

/// Installs the studio fonts once per context.
///
/// The sentinel lives in `Context` data so repeated frames never rebuild the
/// font atlas.
pub fn install_studio_fonts(ctx: &egui::Context) {
    let id = egui::Id::unique("tanova_studio_fonts_installed");
    let installed = ctx.data_mut(|data| data.get_temp_mut_or_default::<bool>(id).to_owned());
    if installed {
        return;
    }
    ctx.set_fonts(studio_font_definitions());
    ctx.data_mut(|data| {
        data.insert_temp(id, true);
    });
}

/// Semi-bold display text in the embedded IBM Plex Sans SemiBold face.
pub fn semibold_text(text: impl Into<String>, size: f32, color: egui::Color32) -> egui::RichText {
    egui::RichText::new(text)
        .size(size)
        .color(color)
        .family(egui::FontFamily::Name(Arc::from(SEMIBOLD_FAMILY)))
}

/// Monospaced telemetry and path text in the embedded IBM Plex Mono face.
pub fn mono_text(text: impl Into<String>, size: f32, color: egui::Color32) -> egui::RichText {
    egui::RichText::new(text)
        .size(size)
        .color(color)
        .family(egui::FontFamily::Monospace)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_fonts_are_real_true_type_binaries() {
        for (name, bytes) in [
            ("IBMPlexSans-Regular", IBMPLEX_SANS_REGULAR),
            ("IBMPlexSans-SemiBold", IBMPLEX_SANS_SEMIBOLD),
            ("IBMPlexMono-Regular", IBMPLEX_MONO_REGULAR),
        ] {
            assert!(
                bytes.len() > 40_000,
                "{name} must be a full font file, not an error page"
            );
            assert_eq!(
                &bytes[..4],
                &[0x00, 0x01, 0x00, 0x00],
                "{name} must start with the TrueType magic"
            );
        }
    }

    #[test]
    fn studio_font_definitions_register_plex_families() {
        let definitions = studio_font_definitions();
        for key in [SANS_REGULAR_KEY, SANS_SEMIBOLD_KEY, MONO_REGULAR_KEY] {
            assert!(
                definitions.font_data.contains_key(key),
                "missing embedded font {key}"
            );
        }

        let proportional = definitions
            .families
            .get(&egui::FontFamily::Proportional)
            .expect("proportional family");
        assert_eq!(
            proportional.first().map(String::as_str),
            Some(SANS_REGULAR_KEY)
        );

        let monospace = definitions
            .families
            .get(&egui::FontFamily::Monospace)
            .expect("monospace family");
        assert_eq!(
            monospace.first().map(String::as_str),
            Some(MONO_REGULAR_KEY)
        );

        let semibold = definitions
            .families
            .get(&egui::FontFamily::Name(Arc::from(SEMIBOLD_FAMILY)))
            .expect("semibold family");
        assert_eq!(
            semibold,
            &vec![SANS_SEMIBOLD_KEY.to_owned(), SANS_REGULAR_KEY.to_owned()]
        );
    }
}
