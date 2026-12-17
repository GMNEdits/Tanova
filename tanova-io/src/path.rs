//! Safe frame-sequence path expansion.
//!
//! Timelines hand us fractional times; file names need integers. The resolver
//! rounds first, then expands the common VFX padding tokens so a missing token
//! never turns into a panic or a malformed path.

use std::path::{Component, Path, PathBuf};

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

/// Returns `true` when `path` contains a frame token understood by
/// [`resolve_sequence_path`] (`%d`, `%0Nd`, or a `####` run).
///
/// Used to tell a real sequence pattern from a literal still path: a still has
/// no token, so it must resolve to the same file at every timeline frame.
pub fn contains_frame_token(path: &str) -> bool {
    let mut rest = path;
    while let Some(index) = rest.find(['%', '#']) {
        rest = &rest[index..];
        if rest.starts_with('#') {
            return true;
        }
        if rest.starts_with("%d") {
            return true;
        }
        if let Some(spec) = rest.strip_prefix("%0") {
            let digits = spec.bytes().take_while(u8::is_ascii_digit).count();
            if digits > 0 && spec[digits..].starts_with('d') {
                return true;
            }
        }
        rest = &rest[1..];
    }
    false
}

/// Lexically normalizes `.` and `..` components without touching the filesystem.
/// Works on missing files, uncreated Write paths, and paths containing
/// `%04d` / `####` tokens.
pub fn normalize_lexical_path(path: &Path) -> PathBuf {
    let mut stack: Vec<Component> = Vec::new();
    let mut has_root = false;
    let mut has_prefix = false;

    for component in path.components() {
        match component {
            Component::Prefix(_) | Component::RootDir => {
                stack.push(component);
                if matches!(component, Component::RootDir) {
                    has_root = true;
                } else {
                    has_prefix = true;
                }
            }
            Component::CurDir => {
                // Drop `.` components.
            }
            Component::ParentDir => {
                if matches!(stack.last(), Some(Component::Normal(_))) {
                    stack.pop();
                } else if has_root || has_prefix {
                    // Drop excess `..` above root/prefix.
                } else {
                    stack.push(component);
                }
            }
            Component::Normal(_) => {
                stack.push(component);
            }
        }
    }

    let mut result = PathBuf::new();
    for c in &stack {
        result.push(c.as_os_str());
    }

    if result.as_os_str().is_empty() {
        if !path.as_os_str().is_empty() && !has_root && !has_prefix {
            PathBuf::from(".")
        } else {
            PathBuf::new()
        }
    } else {
        result
    }
}

/// Returns `true` when `raw` is absolute on the host platform or uses a
/// foreign absolute spelling (Windows drive root, Windows UNC prefix, or a
/// POSIX root).
///
/// Scripts move between Linux and Windows machines, so a path such as
/// `C:\\show\\plate.exr` on Linux or `/mnt/plates/a.exr` on Windows must be
/// treated as an absolute media path, never as a relative filename joined
/// onto the project directory.
pub fn is_foreign_or_absolute_path(raw: &str) -> bool {
    if raw.is_empty() {
        return false;
    }
    if Path::new(raw).is_absolute() {
        return true;
    }
    is_foreign_rooted_path(raw)
}

fn is_posix_rooted(raw: &str) -> bool {
    raw.starts_with('/')
}

fn is_windows_drive_rooted(raw: &str) -> bool {
    let bytes = raw.as_bytes();
    bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && (bytes[2] == b'\\' || bytes[2] == b'/')
}

fn is_windows_unc_rooted(raw: &str) -> bool {
    raw.starts_with("\\\\")
}

fn is_foreign_rooted_path(raw: &str) -> bool {
    is_posix_rooted(raw) || is_windows_drive_rooted(raw) || is_windows_unc_rooted(raw)
}

fn is_foreign_absolute_path(raw: &str) -> bool {
    !Path::new(raw).is_absolute() && is_foreign_rooted_path(raw)
}

fn path_is_foreign_absolute(path: &Path) -> bool {
    path.to_str().is_some_and(is_foreign_absolute_path)
}

/// Resolves `raw` against an optional project directory.
///
/// Host-absolute paths are returned lexically normalized. Foreign-absolute
/// paths (`C:\\...` on Linux, `/...` on Windows, UNC paths on non-Windows)
/// are returned verbatim so separators stay intact and they are never joined
/// onto `project_dir`. Relative paths are joined to `project_dir` when
/// provided, otherwise normalized as-is.
pub fn resolve_project_path(raw: &str, project_dir: Option<&Path>) -> PathBuf {
    if raw.trim().is_empty() {
        return PathBuf::new();
    }
    let p = Path::new(raw);
    if p.is_absolute() {
        return normalize_lexical_path(p);
    }
    if is_foreign_absolute_path(raw) {
        return PathBuf::from(raw);
    }
    if let Some(dir) = project_dir.filter(|d| !d.as_os_str().is_empty()) {
        return normalize_lexical_path(&dir.join(p));
    }
    normalize_lexical_path(p)
}

/// Compares two path components for relativization.
///
/// Drive-letter prefixes are case-insensitive on Windows (`c:` and `C:` are the
/// same drive); every other component comparison is case-sensitive and
/// identical to `Component::PartialEq`. Compiles unconditionally so both Linux
/// and Windows `rustc` type-check every arm (no `#[cfg]` blind spots).
fn component_eq(a: &Component, b: &Component) -> bool {
    if a == b {
        return true;
    }
    match (a, b) {
        (Component::Prefix(pa), Component::Prefix(pb)) => pa
            .as_os_str()
            .to_string_lossy()
            .eq_ignore_ascii_case(&pb.as_os_str().to_string_lossy()),
        _ => false,
    }
}

/// Attempts to express `media_path` relative to `project_dir`.
///
/// Returns `None` if either path is not absolute, their prefix/root differ,
/// or the required parent hops exceed `max_parent_hops`.
pub fn try_make_project_relative(
    media_path: &Path,
    project_dir: &Path,
    max_parent_hops: usize,
) -> Option<PathBuf> {
    if path_is_foreign_absolute(media_path) || path_is_foreign_absolute(project_dir) {
        return None;
    }
    let media = normalize_lexical_path(media_path);
    let project = normalize_lexical_path(project_dir);

    if !media.is_absolute() || !project.is_absolute() {
        return None;
    }

    let media_comps: Vec<Component> = media.components().collect();
    let project_comps: Vec<Component> = project.components().collect();

    // Prefix/RootDir must match.
    let media_root = media_comps
        .first()
        .filter(|c| matches!(c, Component::Prefix(_) | Component::RootDir));
    let project_root = project_comps
        .first()
        .filter(|c| matches!(c, Component::Prefix(_) | Component::RootDir));
    match (media_root, project_root) {
        (Some(m), Some(p)) if !component_eq(m, p) => return None,
        (Some(_), None) | (None, Some(_)) => return None,
        _ => {}
    }

    // Longest common component prefix.
    let mut common = 0;
    for (m, p) in media_comps.iter().zip(project_comps.iter()) {
        if component_eq(m, p) {
            common += 1;
        } else {
            break;
        }
    }

    let parent_hops = project_comps.len().saturating_sub(common);
    if parent_hops > max_parent_hops {
        return None;
    }

    let mut result = PathBuf::new();
    for _ in 0..parent_hops {
        result.push("..");
    }
    for c in media_comps.iter().skip(common) {
        result.push(c.as_os_str());
    }

    if result.as_os_str().is_empty() {
        Some(PathBuf::from("."))
    } else {
        Some(result)
    }
}

/// Rewrites a relative media reference after moving a project, without probing the media.
pub fn rebase_relative_media_path(
    raw: &str,
    old_project_dir: &Path,
    new_project_dir: &Path,
) -> Option<String> {
    if raw.trim().is_empty() {
        return None;
    }
    if is_foreign_absolute_path(raw) {
        return Some(raw.to_string());
    }
    let path = Path::new(raw);
    if path.is_absolute() || old_project_dir == new_project_dir {
        return None;
    }
    let old_dir = std::path::absolute(old_project_dir).ok()?;
    let new_dir = std::path::absolute(new_project_dir).ok()?;
    if normalize_lexical_path(&old_dir) == normalize_lexical_path(&new_dir) {
        return None;
    }
    let media = normalize_lexical_path(&old_dir.join(path));
    let rebased = try_make_project_relative(&media, &new_dir, 2).unwrap_or(media);
    Some(format_portable_path(&rebased))
}

/// Formats a path as a portable UTF-8 string with forward-slash separators
/// for relative paths, preserving exact text for absolute paths.
///
/// Paths with a native root (Windows drive roots like `C:\...`, UNC shares
/// like `\\server\share\...`, or rooted `\foo` paths) keep their exact native
/// spelling. Rebuilding them from components would drop the separator after
/// the drive prefix and silently turn `C:\Users` into `C:Users` on reload.
pub fn format_portable_path(path: &Path) -> String {
    if let Some(raw) = path.to_str()
        && is_foreign_absolute_path(raw)
    {
        return raw.to_string();
    }
    let has_native_root = path
        .components()
        .any(|component| matches!(component, Component::Prefix(_) | Component::RootDir));
    if has_native_root {
        return path.to_string_lossy().into_owned();
    }

    let mut parts: Vec<String> = Vec::new();
    for component in path.components() {
        match component {
            Component::CurDir => {
                parts.push(".".to_string());
            }
            Component::ParentDir => {
                parts.push("..".to_string());
            }
            Component::Normal(os_str) => {
                parts.push(os_str.to_string_lossy().into_owned());
            }
            // Prefix/RootDir are handled by the native-root branch above.
            Component::Prefix(_) | Component::RootDir => {}
        }
    }
    parts.join("/")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rebases_sequence_paths_lexically_without_existing_media() {
        let root = std::env::temp_dir().join(format!("tanova-rebase-io-{}", std::process::id()));
        let old = root.join("source");
        let sibling = root.join("destination");
        for (subdir, filename) in [("plates", "shot.%04d.exr"), ("renders", "shot.####.exr")] {
            let pattern = format!("{subdir}/{filename}");
            assert_eq!(
                rebase_relative_media_path(&format!("./unused/../{pattern}"), &old, &sibling),
                Some(format!("../source/{pattern}"))
            );
            let deep = sibling.join("one").join("two");
            assert_eq!(
                rebase_relative_media_path(&pattern, &old, &deep),
                Some(
                    old.join(subdir)
                        .join(filename)
                        .to_string_lossy()
                        .into_owned()
                )
            );
            assert_eq!(rebase_relative_media_path(&pattern, &old, &old), None);
        }
        let abs = old.join("already.exr");
        assert_eq!(
            rebase_relative_media_path(&abs.to_string_lossy(), &old, &sibling),
            None
        );
        assert_eq!(rebase_relative_media_path("", &old, &sibling), None);
    }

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

    #[test]
    fn normalizes_dot_and_dotdot() {
        assert_eq!(normalize_lexical_path(Path::new(".")), PathBuf::from("."));
        assert_eq!(
            normalize_lexical_path(Path::new("./foo")),
            PathBuf::from("foo")
        );
        assert_eq!(
            normalize_lexical_path(Path::new("foo/./bar")),
            PathBuf::from("foo/bar")
        );
        assert_eq!(
            normalize_lexical_path(Path::new("foo/../bar")),
            PathBuf::from("bar")
        );
        assert_eq!(
            normalize_lexical_path(Path::new("a/b/../../c")),
            PathBuf::from("c")
        );
        assert_eq!(
            normalize_lexical_path(Path::new("a/b/../../../c")),
            PathBuf::from("../c")
        );
        assert_eq!(
            normalize_lexical_path(Path::new("/foo/../bar")),
            PathBuf::from("/bar")
        );
        assert_eq!(normalize_lexical_path(Path::new("")), PathBuf::new());
        assert_eq!(
            normalize_lexical_path(Path::new("plate.%04d.exr")),
            PathBuf::from("plate.%04d.exr")
        );
        assert_eq!(
            normalize_lexical_path(Path::new("beauty.####.exr")),
            PathBuf::from("beauty.####.exr")
        );
    }

    #[test]
    fn resolve_project_path_absolute_unchanged() {
        let p = resolve_project_path("/abs/dir/file.exr", None);
        assert_eq!(p, PathBuf::from("/abs/dir/file.exr"));
    }

    #[test]
    fn resolve_project_path_relative_joined() {
        let p = resolve_project_path("shots/shot.exr", Some(Path::new("/proj")));
        assert_eq!(p, PathBuf::from("/proj/shots/shot.exr"));
    }

    #[test]
    fn resolve_project_path_none_project_dir() {
        let p = resolve_project_path("shots/shot.exr", None);
        assert_eq!(p, PathBuf::from("shots/shot.exr"));
    }

    #[test]
    fn resolve_project_path_empty_raw() {
        let p = resolve_project_path("", Some(Path::new("/proj")));
        assert_eq!(p, PathBuf::new());
        let p = resolve_project_path("   ", Some(Path::new("/proj")));
        assert_eq!(p, PathBuf::new());
    }

    /// Platform-correct absolute root for relativization fixtures.
    /// Windows: `C:/proj` (absolute via drive prefix). Unix: `/proj`.
    #[cfg(windows)]
    const TEST_ROOT: &str = "C:/proj";
    #[cfg(not(windows))]
    const TEST_ROOT: &str = "/proj";

    #[test]
    fn try_make_project_relative_same_dir() {
        let rel = try_make_project_relative(
            Path::new(&format!("{TEST_ROOT}/shot.exr")),
            Path::new(TEST_ROOT),
            10,
        );
        assert_eq!(rel, Some(PathBuf::from("shot.exr")));
    }

    #[test]
    fn try_make_project_relative_child_dir() {
        let rel = try_make_project_relative(
            Path::new(&format!("{TEST_ROOT}/plates/shot.exr")),
            Path::new(TEST_ROOT),
            10,
        );
        assert_eq!(rel, Some(PathBuf::from("plates/shot.exr")));
    }

    #[test]
    fn try_make_project_relative_parent_hops() {
        let rel = try_make_project_relative(
            Path::new(&format!("{TEST_ROOT}/plates/shot.%04d.exr")),
            Path::new(&format!("{TEST_ROOT}/renders")),
            10,
        );
        assert_eq!(rel, Some(PathBuf::from("../plates/shot.%04d.exr")));
    }

    #[test]
    fn try_make_project_relative_exceeds_max_hops() {
        let rel = try_make_project_relative(
            Path::new(&format!("{TEST_ROOT}/a/b/c/d.exr")),
            Path::new(&format!("{TEST_ROOT}/x/y/z/w")),
            2,
        );
        assert_eq!(rel, None);
    }

    #[test]
    fn try_make_project_relative_relative_inputs() {
        let rel = try_make_project_relative(Path::new("relative.exr"), Path::new(TEST_ROOT), 10);
        assert_eq!(rel, None);
        let rel = try_make_project_relative(
            Path::new(&format!("{TEST_ROOT}/abs.exr")),
            Path::new("relative/proj"),
            10,
        );
        assert_eq!(rel, None);
    }

    #[test]
    fn try_make_project_relative_cross_drive_none() {
        // Cross-drive relative paths cannot be expressed with `..`.
        #[cfg(windows)]
        {
            let rel = try_make_project_relative(
                Path::new(r"D:\other\shot.exr"),
                Path::new(r"C:\show"),
                10,
            );
            assert_eq!(rel, None);
        }
        #[cfg(not(windows))]
        {
            // Unix has no drives: differing first components still relativize via `..`.
            let rel =
                try_make_project_relative(Path::new("/other/shot.exr"), Path::new("/show"), 10);
            assert_eq!(rel, Some(PathBuf::from("../other/shot.exr")));
        }
    }

    #[test]
    fn try_make_project_relative_case_insensitive_drive() {
        // Windows drive letters are case-insensitive; `c:` and `C:` are the same
        // drive. Only the drive letter differs in case: directory components are
        // compared case-sensitively by `component_eq`, so `show` must match
        // `show` exactly.
        #[cfg(windows)]
        {
            let rel = try_make_project_relative(
                Path::new(r"C:\show\plates\shot.exr"),
                Path::new(r"c:\show"),
                10,
            );
            assert_eq!(rel, Some(PathBuf::from("plates/shot.exr")));
        }
        #[cfg(not(windows))]
        {
            let rel = try_make_project_relative(
                Path::new(&format!("{TEST_ROOT}/Show/plates/shot.exr")),
                Path::new(TEST_ROOT),
                10,
            );
            assert_eq!(rel, Some(PathBuf::from("Show/plates/shot.exr")));
        }
    }

    #[test]
    fn detects_host_and_foreign_absolute_path_spellings() {
        for raw in [
            "/mnt/plates/a.exr",
            r"C:\show\plate.%04d.exr",
            "C:/show/plate.%04d.exr",
            r"\\nas\vfx\shot.####.exr",
        ] {
            assert!(
                is_foreign_or_absolute_path(raw),
                "{raw} must be recognized as absolute"
            );
        }
        for raw in ["", "plates/a.exr", "../plates/a.exr", "C:relative.exr"] {
            assert!(
                !is_foreign_or_absolute_path(raw),
                "{raw} must stay relative"
            );
        }
    }

    #[test]
    fn foreign_absolute_paths_stay_intact_and_are_never_joined_to_project_dir() {
        let project = Path::new("/proj");
        for raw in [
            r"C:\show\plate.%04d.exr",
            r"\\nas\vfx\shot.####.exr",
            "/mnt/plates/a.exr",
        ] {
            assert_eq!(
                resolve_project_path(raw, Some(project)),
                PathBuf::from(raw),
                "resolve_project_path must preserve {raw}"
            );
            assert_eq!(
                format_portable_path(Path::new(raw)),
                raw,
                "format_portable_path must preserve {raw}"
            );
            if let Some(rebased) = rebase_relative_media_path(
                raw,
                Path::new("/old/project"),
                Path::new("/new/project"),
            ) {
                assert_eq!(
                    rebased, raw,
                    "rebase_relative_media_path must preserve {raw}"
                );
            }
        }
    }

    #[test]
    fn foreign_absolute_paths_are_not_relativized() {
        let project = if cfg!(windows) {
            Path::new(r"C:\proj")
        } else {
            Path::new("/proj")
        };
        if cfg!(windows) {
            assert_eq!(
                try_make_project_relative(Path::new("/mnt/plates/a.exr"), project, 10),
                None,
                "a POSIX absolute path on Windows is foreign"
            );
        } else {
            for raw in [r"C:\show\plate.%04d.exr", r"\\nas\vfx\shot.####.exr"] {
                assert_eq!(
                    try_make_project_relative(Path::new(raw), project, 10),
                    None,
                    "{raw} must not be relativized on Unix"
                );
            }
        }
    }

    #[test]
    fn format_portable_path_relative_forward_slash() {
        let s = format_portable_path(Path::new("a/b/c.exr"));
        assert_eq!(s, "a/b/c.exr");
        let s = format_portable_path(Path::new("."));
        assert_eq!(s, ".");
    }

    #[test]
    fn format_portable_path_absolute_preserved() {
        // A native root must be preserved verbatim on every platform.
        let abs = if cfg!(windows) {
            r"C:\abs\dir\file.exr"
        } else {
            "/abs/dir/file.exr"
        };
        assert_eq!(
            format_portable_path(Path::new(abs)),
            abs,
            "absolute paths must be preserved verbatim"
        );
    }

    #[test]
    fn format_portable_path_preserves_windows_drive_and_unc_roots() {
        // Runs on every platform: on Windows these are drive/UNC/rooted paths
        // (the native-root branch); on Unix they are single relative
        // components, which must also round-trip unchanged.
        for raw in [
            r"C:\Users\foo\project.tnv",
            r"\\server\share\project.tnv",
            r"C:/Users/foo/project.tnv",
            r"\rooted\project.tnv",
        ] {
            assert_eq!(
                format_portable_path(Path::new(raw)),
                raw,
                "path with a native root must be preserved verbatim: {raw}"
            );
        }

        #[cfg(windows)]
        {
            let drive = Path::new(r"C:\Users\foo\project.tnv");
            assert!(drive.is_absolute());
            let saved = format_portable_path(drive);
            assert!(!saved.starts_with('/'), "must not prepend a slash: {saved}");
            assert_eq!(
                normalize_lexical_path(Path::new(&saved)),
                drive,
                "drive-root separator must survive a save/load round trip"
            );
        }
    }

    #[test]
    fn frame_token_detection_accepts_every_supported_spelling() {
        for path in [
            "shot.%04d.exr",
            "shot.%d.exr",
            "shot.%02d.exr",
            "shot.####.exr",
            "a%04d/b%04d.exr",
        ] {
            assert!(super::contains_frame_token(path), "{path} carries a token");
        }
        for path in [
            "shot.exr",
            "shot_v02.exr",
            "date.20261213.jpg",
            "100%_done.jpg",
            "shot.%04.exr",
        ] {
            assert!(
                !super::contains_frame_token(path),
                "{path} must stay a literal path"
            );
        }
    }
}
