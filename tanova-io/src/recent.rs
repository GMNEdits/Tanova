//! Atomic, pure-std `RecentProjects` store.
//!
//! Maintains a bounded, deduplicated list of recently opened project paths,
//! persisted to disk with an atomic same-directory temp-file + rename write.
//! Zero dependencies beyond `std`, zero `unsafe`.

use std::fs::{self, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::path::{format_portable_path, normalize_lexical_path};

/// Maximum number of recent projects kept.
pub const MAX_RECENT_PROJECTS: usize = 10;

/// Magic header line identifying the file format.
const RECENT_HEADER: &str = "# tanova_recent 1";

/// Monotonically increasing counter for unique temp-file names.
static NEXT_RECENT_TEMP: AtomicU64 = AtomicU64::new(0);

/// A bounded, ordered list of recent project paths.
///
/// The most recent entry is at index `0`. Entries are deduplicated: recording
/// an already-present path moves it to the top. The list is truncated to
/// `max_entries`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RecentProjects {
    entries: Vec<PathBuf>,
    max_entries: usize,
}

impl RecentProjects {
    /// Creates a store with [`MAX_RECENT_PROJECTS`] capacity.
    pub fn new() -> Self {
        Self::with_max_entries(MAX_RECENT_PROJECTS)
    }

    /// Creates a store with the given capacity (at least 1).
    pub fn with_max_entries(max_entries: usize) -> Self {
        Self {
            entries: Vec::new(),
            max_entries: max_entries.max(1),
        }
    }

    /// Returns the entries, most recent first.
    pub fn entries(&self) -> &[PathBuf] {
        &self.entries
    }

    /// Number of entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if there are no entries.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Records `path` as the most recent project.
    ///
    /// Rejects empty paths or paths whose string representation contains
    /// `\n` or `\r`. Lexically normalizes via [`normalize_lexical_path`],
    /// removes any existing equal entry, inserts at index `0`, and truncates
    /// to `self.max_entries`.
    pub fn record(&mut self, path: PathBuf) {
        let text = path.to_string_lossy();
        if text.trim().is_empty() || text.contains('\n') || text.contains('\r') {
            return;
        }
        let normalized = normalize_lexical_path(&path);
        // Remove any existing equal entry.
        self.entries.retain(|e| e != &normalized);
        // Insert at top.
        self.entries.insert(0, normalized);
        // Truncate to capacity.
        self.entries.truncate(self.max_entries);
    }

    /// Removes the normalized match for `path`, returning whether an entry was
    /// removed.
    pub fn remove(&mut self, path: &Path) -> bool {
        let normalized = normalize_lexical_path(path);
        let before = self.entries.len();
        self.entries.retain(|e| e != &normalized);
        self.entries.len() < before
    }

    /// Clears all entries.
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Loads from `path`, returning an empty store cleanly on any read or
    /// parse failure (never panics or returns an error).
    ///
    /// Skips blank lines and `#` comment headers. Lexically normalizes each
    /// path, deduplicates preserving first-seen order, and truncates to
    /// [`MAX_RECENT_PROJECTS`].
    pub fn load_from_file(path: &Path) -> Self {
        let Ok(contents) = fs::read_to_string(path) else {
            return Self::new();
        };
        let mut store = Self::new();
        for line in contents.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let p = Path::new(line);
            let text = p.to_string_lossy();
            if text.contains('\n') || text.contains('\r') {
                continue;
            }
            let normalized = normalize_lexical_path(p);
            // Deduplicate preserving first-seen order.
            if !store.entries.contains(&normalized) {
                store.entries.push(normalized);
                if store.entries.len() > MAX_RECENT_PROJECTS {
                    store.entries.pop();
                }
            }
        }
        store
    }

    /// Saves to `path` atomically.
    ///
    /// Creates non-empty parent directories via [`std::fs::create_dir_all`].
    /// Formats [`RECENT_HEADER`] followed by one path per line.
    /// Mirrors `exr.rs`'s atomic write pattern: unique same-directory temp
    /// file (`.tanova_recent_tmp_<pid>_<counter>.tmp`),
    /// `OpenOptions::new().write(true).create_new(true)`, `write_all`,
    /// `flush`, `sync_all`, `drop`, `std::fs::rename`, cleaning up the temp
    /// file on any error.
    pub fn save_to_file(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }

        let serial = NEXT_RECENT_TEMP.fetch_add(1, Ordering::Relaxed);
        let temp = path.with_file_name(format!(
            ".tanova_recent_tmp_{}_{serial}.tmp",
            std::process::id()
        ));
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp)?;

        let mut contents = String::from(RECENT_HEADER);
        contents.push('\n');
        for entry in &self.entries {
            contents.push_str(&format_portable_path(entry));
            contents.push('\n');
        }
        let result = (|| {
            let mut writer = BufWriter::new(file);
            writer.write_all(contents.as_bytes())?;
            writer.flush()?;
            writer.get_ref().sync_all()?;
            drop(writer);
            fs::rename(&temp, path)
        })();

        if result.is_err() {
            let _ = fs::remove_file(&temp);
        }
        result
    }
}

/// Returns the default path for the recent-projects store.
///
/// Linux/Unix: `$XDG_DATA_HOME/tanova/recent_projects.txt` or
/// `$HOME/.local/share/tanova/recent_projects.txt`.
/// Windows: `%LOCALAPPDATA%/tanova/recent_projects.txt` or
/// `%APPDATA%/tanova/recent_projects.txt`.
/// macOS: `$HOME/Library/Application Support/tanova/recent_projects.txt`.
pub fn default_recent_projects_path() -> Option<PathBuf> {
    default_data_dir().map(|dir| dir.join("recent_projects.txt"))
}

pub(crate) fn default_data_dir() -> Option<PathBuf> {
    let base: Option<PathBuf> = if cfg!(target_os = "windows") {
        std::env::var_os("LOCALAPPDATA")
            .or_else(|| std::env::var_os("APPDATA"))
            .map(PathBuf::from)
    } else if cfg!(target_os = "macos") {
        std::env::var_os("HOME").map(|home| PathBuf::from(home).join("Library/Application Support"))
    } else {
        // Linux/Unix
        std::env::var_os("XDG_DATA_HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".local/share"))
            })
    };
    base.map(|b| b.join("tanova"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_path(tag: &str) -> PathBuf {
        let id = std::process::id();
        std::env::temp_dir().join(format!("tanova-recent-{tag}-{id}.txt"))
    }

    #[test]
    fn dedupe_and_move_to_top() {
        let mut store = RecentProjects::new();
        store.record(PathBuf::from("/a"));
        store.record(PathBuf::from("/b"));
        store.record(PathBuf::from("/a")); // /a already present -> move to top
        let entries: Vec<PathBuf> = store.entries().to_vec();
        assert_eq!(entries, vec![PathBuf::from("/a"), PathBuf::from("/b"),]);
    }

    #[test]
    fn max_entries_cap_evicts_oldest() {
        let mut store = RecentProjects::with_max_entries(3);
        for p in ["/1", "/2", "/3", "/4", "/5"] {
            store.record(PathBuf::from(p));
        }
        assert_eq!(store.len(), 3);
        let entries: Vec<PathBuf> = store.entries().to_vec();
        assert_eq!(
            entries,
            vec![
                PathBuf::from("/5"),
                PathBuf::from("/4"),
                PathBuf::from("/3"),
            ]
        );
    }

    #[test]
    fn newline_paths_rejected() {
        let mut store = RecentProjects::new();
        store.record(PathBuf::from("/ok"));
        store.record(PathBuf::from("/bad\n"));
        store.record(PathBuf::from("/bad\r"));
        store.record(PathBuf::from(""));
        assert_eq!(store.len(), 1);
        assert_eq!(store.entries(), &[PathBuf::from("/ok")]);
    }

    #[test]
    fn remove_and_clear() {
        let mut store = RecentProjects::new();
        store.record(PathBuf::from("/a"));
        store.record(PathBuf::from("/b"));
        assert!(store.remove(Path::new("/a")));
        assert!(!store.remove(Path::new("/a"))); // already gone
        assert_eq!(store.len(), 1);
        assert_eq!(store.entries(), &[PathBuf::from("/b")]);
        store.clear();
        assert!(store.is_empty());
    }

    #[test]
    fn save_load_round_trip_no_temp_leftover() {
        let dir = temp_path("roundtrip-dir");
        fs::create_dir_all(&dir).expect("create fixture directory");
        let path = dir.join("recent.txt");

        let mut store = RecentProjects::new();
        store.record(PathBuf::from("/proj/one.tnv"));
        store.record(PathBuf::from("/proj/two.tnv"));
        store.save_to_file(&path).expect("save initial store");
        store.record(PathBuf::from("/proj/three.tnv"));
        store.save_to_file(&path).expect("replace existing store");

        // No temp file left behind.
        let parent = path.parent().expect("parent");
        let tmp_count = std::fs::read_dir(parent)
            .expect("read dir")
            .filter_map(|e| e.ok())
            .filter(|e| {
                e.file_name()
                    .to_string_lossy()
                    .contains(".tanova_recent_tmp_")
            })
            .count();
        assert_eq!(tmp_count, 0, "no leftover temp files");

        let loaded = RecentProjects::load_from_file(&path);
        assert_eq!(loaded.entries(), store.entries());

        fs::remove_dir_all(dir).expect("remove fixture directory");
    }

    #[test]
    fn missing_file_loads_empty() {
        let path = temp_path("missing");
        let _ = std::fs::remove_file(&path);
        let store = RecentProjects::load_from_file(&path);
        assert!(store.is_empty());
    }

    #[test]
    fn with_max_entries_at_least_one() {
        let store = RecentProjects::with_max_entries(0);
        assert_eq!(store.max_entries, 1);
    }

    #[test]
    fn default_recent_projects_path_is_some() {
        let path = default_recent_projects_path();
        assert!(path.is_some());
        let p = path.unwrap();
        assert!(p.to_string_lossy().contains("tanova"));
        assert!(p.to_string_lossy().ends_with("recent_projects.txt"));
    }
}
