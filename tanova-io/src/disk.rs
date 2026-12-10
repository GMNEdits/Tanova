//! Crash-proof media disk cache with one background loader.
//!
//! A viewer scrub can request the same frame dozens of times while the file is
//! still on disk. [`DiskCache`] collapses those requests into a single load:
//! the first caller marks the path `Loading` and queues it, every later caller
//! observes `Loading` and returns `None`. Exactly one I/O thread drains the
//! queue, so a missing or corrupt file can only ever fail one load.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

use crossbeam_channel::{Sender, unbounded};
use tanova_kernel::{KernelMessage, MemoryGovernor, NodeError};
use tanova_render::Raster2D;

use crate::image_io::load_image;

/// Maximum number of successfully loaded frames kept in memory.
pub const CACHE_CAPACITY: usize = 32;

const DEFAULT_MAX_DISK_CACHE_BYTES: usize = 512 * 1024 * 1024;

/// The state of one path in the cache.
#[derive(Debug, Clone)]
pub enum CacheEntry {
    /// A worker is loading this path right now.
    Loading,
    /// The pixels are available.
    Ready(Arc<Raster2D>),
    /// The file was missing, corrupt, or denied by the governor.
    Failed,
}

/// A read-only snapshot of one path's state.
#[derive(Debug, Clone)]
pub enum CacheStatus {
    /// The path has never been requested.
    Missing,
    /// A worker is loading the path.
    Loading,
    /// The pixels are available.
    Ready(Arc<Raster2D>),
    /// The last load attempt failed.
    Failed,
}

enum Entry {
    Loading(u64),
    Ready { raster: Arc<Raster2D>, bytes: usize },
    Failed(Instant),
}

struct DiskCacheState {
    map: HashMap<String, Entry>,
    history: VecDeque<String>,
    next_token: u64,
    cached_bytes: usize,
    max_bytes: usize,
    retry_cooldown: Duration,
}

impl DiskCacheState {
    fn is_current(&self, request: &LoadRequest) -> bool {
        matches!(self.map.get(&request.path), Some(Entry::Loading(token)) if *token == request.token)
    }

    fn touch(&mut self, path: &str) {
        if let Some(index) = self.history.iter().position(|key| key == path)
            && let Some(key) = self.history.remove(index)
        {
            self.history.push_back(key);
        }
    }

    fn pop_oldest(&mut self) -> Option<Arc<Raster2D>> {
        let path = self.history.pop_front()?;
        let Some(Entry::Ready { raster, bytes }) = self.map.remove(&path) else {
            return None;
        };
        self.cached_bytes -= bytes;
        Some(raster)
    }

    fn trim(&mut self) -> Vec<Arc<Raster2D>> {
        let mut evicted = Vec::new();
        while self.history.len() > CACHE_CAPACITY
            || (self.max_bytes > 0 && self.cached_bytes > self.max_bytes && self.history.len() > 1)
        {
            let Some(raster) = self.pop_oldest() else {
                break;
            };
            evicted.push(raster);
        }
        evicted
    }
}

struct LoadRequest {
    path: String,
    token: u64,
    governor: Option<MemoryGovernor>,
}

type Loader = dyn Fn(&str, Option<&MemoryGovernor>) -> Result<Raster2D, NodeError> + Send + Sync;

/// Shared frame cache backed by exactly one background I/O thread.
#[derive(Clone)]
pub struct DiskCache {
    state: Arc<Mutex<DiskCacheState>>,
    requests: Sender<LoadRequest>,
}

impl DiskCache {
    /// Creates a cache whose worker loads supported media files.
    ///
    /// `kernel_tx` receives a [`KernelMessage::TriggerRender`] after every
    /// completed load so the viewer can pick up newly ready pixels.
    pub fn new(kernel_tx: Sender<KernelMessage>) -> Self {
        Self::with_loader(kernel_tx, load_image)
    }

    /// Creates a cache with an injectable loader.
    ///
    /// This is primarily a test seam; production code uses [`DiskCache::new`].
    pub fn with_loader<F>(kernel_tx: Sender<KernelMessage>, loader: F) -> Self
    where
        F: Fn(&str, Option<&MemoryGovernor>) -> Result<Raster2D, NodeError> + Send + Sync + 'static,
    {
        let (requests, receiver) = unbounded::<LoadRequest>();
        let state = Arc::new(Mutex::new(DiskCacheState {
            map: HashMap::new(),
            history: VecDeque::new(),
            next_token: 0,
            cached_bytes: 0,
            max_bytes: DEFAULT_MAX_DISK_CACHE_BYTES,
            retry_cooldown: Duration::from_secs(2),
        }));

        let worker_state = Arc::clone(&state);
        let loader: Arc<Loader> = Arc::new(loader);

        let _ = thread::Builder::new()
            .name("tanova-io".to_string())
            .spawn(move || {
                while let Ok(request) = receiver.recv() {
                    let result = load_with_retry(&worker_state, &request, &*loader);
                    let result = match result {
                        Ok(raster) => {
                            let bytes = raster.estimated_bytes();
                            Entry::Ready {
                                raster: Arc::new(raster),
                                bytes,
                            }
                        }
                        Err(_) => Entry::Failed(Instant::now()),
                    };

                    let mut state = lock_state(&worker_state);
                    if !state.is_current(&request) {
                        continue;
                    }
                    if let Entry::Ready { bytes, .. } = &result {
                        state.cached_bytes += bytes;
                        state.history.push_back(request.path.clone());
                    }
                    state.map.insert(request.path, result);
                    let evicted = state.trim();
                    drop(state);
                    drop(evicted);

                    let _ = kernel_tx.send(KernelMessage::TriggerRender);
                }
            });

        Self { state, requests }
    }

    /// Returns cached pixels, or queues a load and returns `None`.
    ///
    /// Concurrent requests share a load. Failed requests can retry after the cooldown.
    pub fn get_or_load(
        &self,
        path: String,
        governor: Option<MemoryGovernor>,
    ) -> Option<Arc<Raster2D>> {
        let mut state = lock_state(&self.state);
        match state.map.get(&path) {
            Some(Entry::Ready { raster, .. }) => {
                let raster = Arc::clone(raster);
                state.touch(&path);
                return Some(raster);
            }
            Some(Entry::Loading(_)) => return None,
            Some(Entry::Failed(at)) if at.elapsed() < state.retry_cooldown => return None,
            _ => {}
        }

        let token = state.next_token.checked_add(1)?;
        state.next_token = token;
        state.map.insert(path.clone(), Entry::Loading(token));
        drop(state);

        if let Err(error) = self.requests.send(LoadRequest {
            path,
            token,
            governor,
        }) {
            let mut state = lock_state(&self.state);
            if state.is_current(&error.0) {
                state
                    .map
                    .insert(error.0.path, Entry::Failed(Instant::now()));
            }
        }

        None
    }

    /// Snapshots the current state of one path and records ready-frame access.
    pub fn status(&self, path: &str) -> CacheStatus {
        let mut state = lock_state(&self.state);
        match state.map.get(path) {
            Some(Entry::Loading(_)) => CacheStatus::Loading,
            Some(Entry::Ready { raster, .. }) => {
                let raster = Arc::clone(raster);
                // Read uses this fast path before requesting a new load.
                state.touch(path);
                CacheStatus::Ready(raster)
            }
            Some(Entry::Failed(_)) => CacheStatus::Failed,
            None => CacheStatus::Missing,
        }
    }

    /// Returns `true` if the last load for `path` failed.
    pub fn is_failed(&self, path: &str) -> bool {
        matches!(self.status(path), CacheStatus::Failed)
    }

    /// Returns `true` if `path` is currently cached in any state.
    pub fn contains(&self, path: &str) -> bool {
        lock_state(&self.state).map.contains_key(path)
    }

    /// Number of tracked paths (including `Loading` and `Failed`).
    pub fn len(&self) -> usize {
        lock_state(&self.state).map.len()
    }

    /// Returns `true` when no path is tracked.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Updates the cache budget and trims older frames. Zero disables the byte limit.
    pub fn set_max_bytes(&self, bytes: usize) {
        let mut state = lock_state(&self.state);
        state.max_bytes = bytes;
        let evicted = state.trim();
        drop(state);
        drop(evicted);
    }

    /// Estimated dense bytes held by ready cache entries.
    pub fn cached_bytes(&self) -> usize {
        lock_state(&self.state).cached_bytes
    }

    /// Changes the delay before a failed path can be queued again.
    pub fn set_retry_cooldown(&self, cooldown: Duration) {
        lock_state(&self.state).retry_cooldown = cooldown;
    }

    /// Invalidates all entries, including queued and in-flight loads.
    pub fn clear(&self) {
        let mut state = lock_state(&self.state);
        let entries = std::mem::take(&mut state.map);
        state.history.clear();
        state.cached_bytes = 0;
        drop(state);
        drop(entries);
    }

    /// Invalidates one exact cache key.
    pub fn invalidate_path(&self, path: &str) -> bool {
        self.invalidate_matching(|key| key == path) != 0
    }

    /// Invalidates all paths satisfying the predicate, including in-flight loads.
    pub fn invalidate_matching<F>(&self, predicate: F) -> usize
    where
        F: Fn(&str) -> bool,
    {
        let mut state = lock_state(&self.state);
        let paths: Vec<_> = state
            .map
            .keys()
            .filter(|path| predicate(path))
            .cloned()
            .collect();
        state.history.retain(|path| !paths.contains(path));
        let mut evicted = Vec::new();
        for path in &paths {
            if let Some(Entry::Ready { raster, bytes }) = state.map.remove(path) {
                state.cached_bytes -= bytes;
                evicted.push(raster);
            }
        }
        drop(state);
        drop(evicted);
        paths.len()
    }
}

fn load_with_retry(
    cache: &Mutex<DiskCacheState>,
    request: &LoadRequest,
    loader: &Loader,
) -> Result<Raster2D, NodeError> {
    let governor = request.governor.as_ref();
    let load = || {
        // A cartridge bug must not kill the only I/O thread.
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            loader(&request.path, governor)
        }))
        .unwrap_or_else(|_| Err(NodeError::Other("Disk cache loader panicked".into())))
    };

    if let Some(governor) = governor.filter(|g| g.max_bytes() < usize::MAX) {
        loop {
            let evicted = {
                let mut state = lock_state(cache);
                if state.is_current(request)
                    && ((state.max_bytes > 0 && state.cached_bytes > state.max_bytes)
                        || governor.allocated_bytes() > governor.max_bytes() / 2)
                {
                    state.pop_oldest()
                } else {
                    None
                }
            };
            if evicted.is_none() {
                break;
            }
            drop(evicted);
        }
    }

    loop {
        if !lock_state(cache).is_current(request) {
            return Err(NodeError::Other("Disk cache request invalidated".into()));
        }
        let result = load();
        let (Some(governor), Err(NodeError::MemoryExceeded { .. })) = (governor, &result) else {
            return result;
        };

        let before = governor.allocated_bytes();
        let evicted = {
            let mut state = lock_state(cache);
            if !state.is_current(request) {
                return result;
            }
            state.pop_oldest()
        };
        if evicted.is_none() {
            return result;
        }
        drop(evicted);
        if governor.allocated_bytes() >= before {
            return result;
        }
    }
}

fn lock_state(state: &Mutex<DiskCacheState>) -> MutexGuard<'_, DiskCacheState> {
    state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    use crossbeam_channel::unbounded;
    use tanova_render::{BBox, EdgeMode, Format};

    use super::*;

    fn empty_raster() -> Raster2D {
        Raster2D::new(
            Format::new("test", 1, 1, 1.0),
            BBox::new(0, 0, 1, 1),
            EdgeMode::BlackOutside,
        )
    }

    fn wait_until(mut predicate: impl FnMut() -> bool) -> bool {
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            if predicate() {
                return true;
            }
            thread::sleep(Duration::from_millis(1));
        }
        predicate()
    }

    fn wait_ready(cache: &DiskCache, path: &str) {
        assert!(
            wait_until(|| matches!(cache.status(path), CacheStatus::Ready(_))),
            "`{path}` never became ready"
        );
    }

    #[test]
    fn disk_cache_evicts_and_retries_on_memory_exceeded_for_large_frames() {
        use tanova_render::{Channel, ChannelPlane, TILE_PIXELS, TileBuffer, TileCoord};

        let tile_bytes = TILE_PIXELS * std::mem::size_of::<f32>();
        let governor = MemoryGovernor::new(2 * tile_bytes);
        let (kernel_tx, _) = unbounded();
        let attempts = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&attempts);
        let cache = DiskCache::with_loader(kernel_tx, move |path, governor| {
            let tiles = if path == "a.exr" {
                1
            } else {
                counter.fetch_add(1, Ordering::SeqCst);
                2
            };
            let mut raster = empty_raster();
            let mut plane = ChannelPlane::new();
            for tx in 0..tiles {
                let tile = Arc::new(TileBuffer::new_dense(0.5, governor)?);
                plane.insert(TileCoord::new(tx, 0), tile);
            }
            raster.insert_channel(Channel::RgbaRed, plane);
            Ok(raster)
        });

        cache.get_or_load("a.exr".into(), Some(governor.clone()));
        wait_ready(&cache, "a.exr");
        assert_eq!(cache.cached_bytes(), tile_bytes);
        cache.get_or_load("b.exr".into(), Some(governor.clone()));
        wait_ready(&cache, "b.exr");
        assert!(!cache.contains("a.exr"));
        assert_eq!(attempts.load(Ordering::SeqCst), 2);
        assert_eq!(cache.cached_bytes(), 2 * tile_bytes);
        assert_eq!(governor.allocated_bytes(), governor.max_bytes());
        cache.clear();
        assert_eq!(cache.cached_bytes(), 0);
        assert_eq!(governor.allocated_bytes(), 0);
    }

    #[test]
    fn disk_cache_invalidate_path_rejects_stale_inflight_load_and_failed_retries_after_cooldown() {
        let (kernel_tx, kernel_rx) = unbounded();
        let (started_tx, started_rx) = unbounded();
        let (resume_tx, resume_rx) = unbounded();
        let attempts = AtomicUsize::new(0);
        let cache = DiskCache::with_loader(kernel_tx, move |_, _| {
            match attempts.fetch_add(1, Ordering::SeqCst) {
                0 => {
                    started_tx.send(()).expect("signal started");
                    resume_rx.recv().expect("resume stale load");
                    Ok(empty_raster())
                }
                1 => Err(NodeError::Other("file has not arrived".into())),
                _ => Ok(empty_raster()),
            }
        });
        let path = "late.exr";
        cache.get_or_load(path.into(), None);
        started_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("worker started");
        assert!(cache.invalidate_path(path));
        cache.get_or_load(path.into(), None);
        resume_tx.send(()).expect("unblock stale load");
        kernel_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("fresh failure notification");
        assert!(cache.is_failed(path));
        assert!(cache.get_or_load(path.into(), None).is_none());
        assert!(cache.is_failed(path));
        assert!(kernel_rx.try_recv().is_err());

        let cooldown = Duration::from_millis(20);
        cache.set_retry_cooldown(cooldown);
        thread::sleep(cooldown);
        cache.get_or_load(path.into(), None);
        wait_ready(&cache, path);
    }

    #[test]
    fn thundering_herd_loads_only_once() {
        let (kernel_tx, _kernel_rx) = unbounded();
        let loads = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&loads);

        let cache = DiskCache::with_loader(kernel_tx, move |_path, _governor| {
            counter.fetch_add(1, Ordering::SeqCst);
            thread::sleep(Duration::from_millis(40));
            Ok(empty_raster())
        });

        assert!(cache.get_or_load("a.exr".to_string(), None).is_none());
        assert!(cache.get_or_load("a.exr".to_string(), None).is_none());
        assert!(matches!(cache.status("a.exr"), CacheStatus::Loading));

        wait_ready(&cache, "a.exr");
        assert_eq!(loads.load(Ordering::SeqCst), 1);
        assert!(cache.get_or_load("a.exr".to_string(), None).is_some());
    }

    #[test]
    fn evicts_the_least_recently_used_frame_at_capacity() {
        let (kernel_tx, _kernel_rx) = unbounded();
        let cache = DiskCache::with_loader(kernel_tx, |_path, _governor| Ok(empty_raster()));

        let mut paths = Vec::new();
        for index in 0..(CACHE_CAPACITY + 1) {
            if index == CACHE_CAPACITY {
                assert!(cache.get_or_load("frame_0000.exr".into(), None).is_some());
            }
            let path = format!("frame_{index:04}.exr");
            paths.push(path.clone());
            let _ = cache.get_or_load(path.clone(), None);
            wait_ready(&cache, &path);
        }

        assert_eq!(cache.len(), CACHE_CAPACITY);
        assert!(
            cache.contains(&paths[0]),
            "recently used frame should survive"
        );
        assert!(
            !cache.contains(&paths[1]),
            "coldest frame should be evicted"
        );
        assert!(cache.contains(&paths[CACHE_CAPACITY]));
    }

    #[test]
    fn missing_file_becomes_failed_without_panicking() {
        let (kernel_tx, _kernel_rx) = unbounded();
        let cache = DiskCache::new(kernel_tx);

        let path = std::env::temp_dir().join(format!(
            "tanova-missing-{}-{}.exr",
            std::process::id(),
            "disk-cache"
        ));
        let path = path.to_string_lossy().into_owned();
        let _ = std::fs::remove_file(&path);

        assert!(cache.get_or_load(path.clone(), None).is_none());
        assert!(wait_until(|| cache.is_failed(&path)));
        assert!(matches!(cache.status(&path), CacheStatus::Failed));
    }

    #[test]
    fn corrupt_exr_file_transitions_disk_cache_to_failed_without_crashing_worker() {
        let (kernel_tx, _kernel_rx) = unbounded();
        let cache = DiskCache::new(kernel_tx);

        let governor = MemoryGovernor::new(8 * 1024 * 1024);
        let path = std::env::temp_dir().join(format!(
            "tanova-corrupt-{}-{}.exr",
            std::process::id(),
            "disk-cache"
        ));
        std::fs::write(&path, b"definitely not an OpenEXR file").expect("write corrupt EXR");
        let path = path.to_string_lossy().into_owned();

        assert!(
            cache
                .get_or_load(path.clone(), Some(governor.clone()))
                .is_none()
        );
        assert!(wait_until(|| cache.is_failed(&path)));
        assert!(matches!(cache.status(&path), CacheStatus::Failed));

        assert_eq!(governor.allocated_bytes(), 0);

        // The worker survives a corrupt file and can still load a valid one.
        let good = std::env::temp_dir().join(format!(
            "tanova-good-{}-{}.exr",
            std::process::id(),
            "disk-cache"
        ));
        let good = good.to_string_lossy().into_owned();
        exr::prelude::write_rgba_file(std::path::Path::new(&good), 1, 1, |_x, _y| {
            (1.0_f32, 0.5, 0.25, 1.0)
        })
        .expect("write valid EXR");
        assert!(cache.get_or_load(good.clone(), None).is_none());
        assert!(wait_until(|| matches!(
            cache.status(&good),
            CacheStatus::Ready(_)
        )));

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&good);
    }

    #[test]
    fn a_panicking_loader_is_contained() {
        let (kernel_tx, _kernel_rx) = unbounded();
        let cache = DiskCache::with_loader(kernel_tx, |_path, _governor| {
            panic!("loader exploded");
        });

        assert!(cache.get_or_load("boom.exr".to_string(), None).is_none());
        assert!(wait_until(|| cache.is_failed("boom.exr")));
    }
}
