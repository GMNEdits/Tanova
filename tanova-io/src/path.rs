//! Safe frame-sequence path expansion.
//!
//! Timelines hand us fractional times; file names need integers. The resolver
//! rounds first, then expands the common VFX padding tokens so a missing token
//! never turns into a panic or a malformed path.

/// Rounds the frame and expands every printf-style frame token or hash run.
/// Unsupported tokens and plain paths are preserved.
pub fn resolve_sequence_path(path: &str, frame: f64) -> String {
    let frame = frame.round() as i64;
    let mut resolved = String::with_capacity(path.len());
    let mut rest = path;
    while let Some(index) = rest.find(['%', '#']) {
        resolved.push_str(&rest[..index]);
        rest = &rest[index..];
        let (token_len, width) = if rest.starts_with('#') {
            let width = rest.bytes().take_while(|&byte| byte == b'#').count();
            (width, width)
        } else if rest.starts_with("%d") {
            (2, 0)
        } else if let Some(spec) = rest.strip_prefix("%0") {
            let digits = spec.bytes().take_while(u8::is_ascii_digit).count();
            if digits == 0 || !spec[digits..].starts_with('d') {
                resolved.push('%');
                rest = &rest[1..];
                continue;
            }
            // Avoid allocating more than a filesystem path can reasonably hold.
            let width = spec[..digits].parse::<usize>().unwrap_or(4096).min(4096);
            (digits + 3, width)
        } else {
            resolved.push('%');
            rest = &rest[1..];
            continue;
        };
        use std::fmt::Write as _;
        let _ = write!(resolved, "{frame:0width$}");
        rest = &rest[token_len..];
    }
    resolved.push_str(rest);
    resolved
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expands_variable_widths_and_unicode_paths() {
        assert_eq!(
            resolve_sequence_path("撮影/%02d/%05d/%06d/%d/##/#####.exr", 9.8),
            "撮影/10/00010/000010/10/10/00010.exr"
        );
        assert_eq!(
            resolve_sequence_path("shot.%weird.exr", 2.0),
            "shot.%weird.exr"
        );
    }

    #[test]
    fn rounds_sub_frames_before_padding() {
        assert_eq!(
            resolve_sequence_path("plate.%04d.exr", 12.8),
            "plate.0013.exr"
        );
        assert_eq!(
            resolve_sequence_path("plate.%04d.exr", 12.2),
            "plate.0012.exr"
        );
    }

    #[test]
    fn expands_hash_tokens() {
        assert_eq!(
            resolve_sequence_path("beauty.####.exr", 7.0),
            "beauty.0007.exr"
        );
        assert_eq!(
            resolve_sequence_path("beauty.###.exr", 7.0),
            "beauty.007.exr"
        );
    }

    #[test]
    fn leaves_plain_paths_untouched() {
        assert_eq!(
            resolve_sequence_path("single_plate.exr", 42.0),
            "single_plate.exr"
        );
    }

    #[test]
    fn expands_every_token_in_a_path() {
        assert_eq!(
            resolve_sequence_path("shot_%03d/plate.####.exr", 5.0),
            "shot_005/plate.0005.exr"
        );
    }

    #[test]
    fn keeps_negative_frames_parseable() {
        assert_eq!(
            resolve_sequence_path("plate.%04d.exr", -1.0),
            "plate.-001.exr"
        );
    }
}
