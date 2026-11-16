//! F4.5: incremental filesystem watcher pipeline.
//!
//! `uv-platform::NotifyFileWatcher` emits one [`WatchEvent`] per OS notification. Applying each
//! event as it arrives would reindex the same file once per write chunk and would let two workers
//! touch one asset, so the actor keeps a per-library buffer that
//!
//! 1. **coalesces** events describing the same path (`create` + `modify` is one `create`,
//!    `create` + `delete` cancels out, rename chains collapse into one relocation);
//! 2. **debounces** the batch: nothing is applied until the window opened by the first pending
//!    event elapses ([`WatchEventBuffer::debounce`], default [`DEFAULT_WATCH_DEBOUNCE_MS`],
//!    configurable through `RuntimeSettings::watch_debounce_ms`); later events join the batch
//!    instead of pushing the deadline forward, so a continuous stream of writes cannot starve it;
//! 3. keeps the batch buffered while a scan is running, so no event is lost; the batch is applied
//!    when the scan finishes.
//!
//! DB libraries apply the batch through
//! [`uv_ingest::IngestOrchestrator::handle_watch_events_on_volume`], which only touches the paths
//! in the batch (create/modify re-enqueue that file, rename relocates the row, delete marks it
//! `Missing`) and never reindexes the library. JSON-only libraries have no per-path pipeline, so
//! they keep the documented fallback: one full library rescan per batch.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use uv_core::{WatchEvent, WatchEventKind};

/// Default quiet window before a watcher batch is applied (500 ms).
pub const DEFAULT_WATCH_DEBOUNCE_MS: u64 = 500;

/// Lower bound accepted from `RuntimeSettings::watch_debounce_ms`.
const MIN_WATCH_DEBOUNCE_MS: u64 = 50;

/// Upper bound accepted from `RuntimeSettings::watch_debounce_ms`.
const MAX_WATCH_DEBOUNCE_MS: u64 = 10_000;

/// Clamps the configured debounce to a usable range (`0` means "use the default").
#[must_use]
pub fn debounce_from_ms(ms: u64) -> Duration {
    let ms = if ms == 0 {
        DEFAULT_WATCH_DEBOUNCE_MS
    } else {
        ms
    };
    Duration::from_millis(ms.clamp(MIN_WATCH_DEBOUNCE_MS, MAX_WATCH_DEBOUNCE_MS))
}

/// Per-library debounce/coalescing buffer for raw watcher events (F4.5).
///
/// Events are keyed by their *current* path, so a batch never contains two entries for the same
/// file. The deadline is set by the first pending event and never extended, which bounds how long
/// a burst can delay indexing.
#[derive(Debug)]
pub struct WatchEventBuffer {
    library_dir: PathBuf,
    debounce: Duration,
    events: BTreeMap<PathBuf, WatchEvent>,
    deadline: Option<Instant>,
}

impl WatchEventBuffer {
    /// Creates an empty buffer for the library at `library_dir`.
    #[must_use]
    pub fn new(library_dir: PathBuf, debounce: Duration) -> Self {
        Self {
            library_dir,
            debounce,
            events: BTreeMap::new(),
            deadline: None,
        }
    }

    /// Library directory this buffer belongs to.
    #[must_use]
    pub fn library_dir(&self) -> &Path {
        &self.library_dir
    }

    /// Quiet window applied before [`Self::take_due`] hands a batch over.
    #[must_use]
    pub fn debounce(&self) -> Duration {
        self.debounce
    }

    /// Replaces the quiet window without dropping the events already buffered.
    pub fn set_debounce(&mut self, debounce: Duration) {
        self.debounce = debounce;
    }

    /// Number of coalesced events waiting.
    #[must_use]
    pub fn len(&self) -> usize {
        self.events.len()
    }

    /// `true` when no event is waiting.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    /// Coalesces a whole poll of watcher events into the buffer.
    pub fn push_all(&mut self, events: impl IntoIterator<Item = WatchEvent>) {
        for event in events {
            self.push(event);
        }
    }

    /// Coalesces one watcher event into the buffer.
    pub fn push(&mut self, event: WatchEvent) {
        self.deadline.get_or_insert_with(Instant::now);
        match event.kind {
            WatchEventKind::Created | WatchEventKind::Modified => {
                self.push_create_or_modify(event);
            }
            WatchEventKind::Removed => self.push_removed(event.path),
            WatchEventKind::Renamed => self.push_renamed(event),
        }
    }

    /// `true` once the debounce window elapsed with pending events.
    #[must_use]
    pub fn is_due(&self, now: Instant) -> bool {
        match (self.events.is_empty(), self.deadline) {
            (false, Some(deadline)) => now >= deadline + self.debounce,
            _ => false,
        }
    }

    /// Returns the coalesced batch when the debounce window elapsed, leaving the buffer empty.
    pub fn take_due(&mut self, now: Instant) -> Vec<WatchEvent> {
        if self.is_due(now) {
            self.take_all()
        } else {
            Vec::new()
        }
    }

    /// Drains the coalesced batch unconditionally (scan finished, shutdown of the batch).
    pub fn take_all(&mut self) -> Vec<WatchEvent> {
        self.deadline = None;
        std::mem::take(&mut self.events).into_values().collect()
    }

    /// Drops every pending event (library switch, watcher restart).
    pub fn clear(&mut self) {
        self.deadline = None;
        self.events.clear();
    }

    /// `create` + `modify` -> one `create`; `modify` + `create` (recreate) -> `create`;
    /// `delete` + `create` (recreate) -> `create`; `rename` + `modify` -> `rename`.
    fn push_create_or_modify(&mut self, event: WatchEvent) {
        match self.events.get_mut(&event.path) {
            Some(existing) => match existing.kind {
                WatchEventKind::Created | WatchEventKind::Modified | WatchEventKind::Renamed => {
                    if existing.kind == WatchEventKind::Modified
                        && event.kind == WatchEventKind::Created
                    {
                        existing.kind = WatchEventKind::Created;
                    }
                }
                WatchEventKind::Removed => {
                    existing.kind = WatchEventKind::Created;
                    existing.old_path = None;
                }
            },
            None => {
                self.events.insert(event.path.clone(), event);
            }
        }
    }

    /// `create` + `delete` cancels out; `rename(to)` + `delete` becomes a removal of the source;
    /// `modify` + `delete` becomes one `delete`.
    fn push_removed(&mut self, path: PathBuf) {
        // A removal of a path that already moved away inside this window is stale: the row now
        // lives at the rename destination.
        if self.events.values().any(|event| {
            event.kind == WatchEventKind::Renamed
                && event.old_path.as_deref() == Some(path.as_path())
        }) {
            return;
        }

        match self.events.remove(&path) {
            Some(existing) => match existing.kind {
                WatchEventKind::Created => {
                    // The file appeared and vanished inside the window: nothing to index.
                }
                WatchEventKind::Renamed => {
                    if let Some(old_path) = existing.old_path {
                        self.events.insert(
                            old_path.clone(),
                            WatchEvent {
                                kind: WatchEventKind::Removed,
                                path: old_path,
                                old_path: None,
                            },
                        );
                    }
                }
                WatchEventKind::Modified | WatchEventKind::Removed => {
                    self.events.insert(
                        path.clone(),
                        WatchEvent {
                            kind: WatchEventKind::Removed,
                            path,
                            old_path: None,
                        },
                    );
                }
            },
            None => {
                self.events.insert(
                    path.clone(),
                    WatchEvent {
                        kind: WatchEventKind::Removed,
                        path,
                        old_path: None,
                    },
                );
            }
        }
    }

    /// Collapses rename chains (`a -> b`, `b -> c` becomes `a -> c`) and merges with any event
    /// already pending at the destination.
    fn push_renamed(&mut self, event: WatchEvent) {
        let Some(mut old_path) = event.old_path.clone() else {
            // A rename without a source cannot be relocated; index the destination instead.
            self.push_create_or_modify(WatchEvent {
                kind: WatchEventKind::Created,
                path: event.path,
                old_path: None,
            });
            return;
        };

        if let Some(previous) = self.events.remove(&old_path) {
            match previous.kind {
                WatchEventKind::Created => {
                    // The file appeared and moved inside the window: no row exists at the source
                    // yet, so the destination is simply a new file.
                    self.push_create_or_modify(WatchEvent {
                        kind: WatchEventKind::Created,
                        path: event.path,
                        old_path: None,
                    });
                    return;
                }
                WatchEventKind::Removed => {
                    // Deleted and then renamed *from* that path: there is nothing to relocate.
                    return;
                }
                WatchEventKind::Renamed => {
                    if let Some(source) = previous.old_path {
                        old_path = source;
                    }
                }
                WatchEventKind::Modified => {}
            }
        }

        // Any event already sitting at the destination is superseded by the relocation: a row can
        // only end up at one path. Two sources renaming onto the same path keep the latest.
        self.events.remove(&event.path);
        self.events.insert(
            event.path.clone(),
            WatchEvent {
                kind: WatchEventKind::Renamed,
                path: event.path,
                old_path: Some(old_path),
            },
        );
    }
}

/// Expands the registered roots with their canonical forms (F4.5).
///
/// `notify` reports paths with the same prefix it was given, but a root registered through
/// `AppCommand::AddRoot` and one seeded directly in `library.db` may differ in canonicalization.
/// Checking both forms keeps the batch attributable to a root without re-canonicalizing per event.
#[must_use]
pub fn resolve_roots(roots: &[PathBuf]) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = Vec::with_capacity(roots.len() * 2);
    for root in roots {
        for candidate in [
            root.clone(),
            root.canonicalize().unwrap_or_else(|_| root.clone()),
        ] {
            if !out.contains(&candidate) {
                out.push(candidate);
            }
        }
    }
    out
}

/// Longest candidate root containing `path`.
///
/// The returned root is the exact string the orchestrator must receive: it is used as the
/// `strip_prefix` base of `rel_path`, so it has to be a prefix of the event path.
#[must_use]
pub fn root_for_path<'a>(candidates: &'a [PathBuf], path: &Path) -> Option<&'a PathBuf> {
    candidates
        .iter()
        .filter(|root| path.starts_with(root))
        .max_by_key(|root| root.as_os_str().len())
}

/// `true` when the event may describe a media file (create/modify/rename target or source).
#[must_use]
pub fn is_media_event(event: &WatchEvent) -> bool {
    uv_ingest::is_supported_media_path(&event.path).is_some()
        || event
            .old_path
            .as_deref()
            .and_then(uv_ingest::is_supported_media_path)
            .is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn buffer() -> WatchEventBuffer {
        WatchEventBuffer::new(PathBuf::from("lib"), debounce_from_ms(500))
    }

    fn event(kind: WatchEventKind, path: &str, old_path: Option<&str>) -> WatchEvent {
        WatchEvent {
            kind,
            path: PathBuf::from(path),
            old_path: old_path.map(PathBuf::from),
        }
    }

    #[test]
    fn debounce_is_clamped_and_zero_means_default() {
        assert_eq!(debounce_from_ms(0), Duration::from_millis(500));
        assert_eq!(debounce_from_ms(1), Duration::from_millis(50));
        assert_eq!(debounce_from_ms(750), Duration::from_millis(750));
        assert_eq!(debounce_from_ms(60_000), Duration::from_millis(10_000));
    }

    #[test]
    fn create_plus_modify_is_a_single_create() {
        let mut buffer = buffer();
        buffer.push_all([
            event(WatchEventKind::Created, "a.png", None),
            event(WatchEventKind::Modified, "a.png", None),
            event(WatchEventKind::Modified, "a.png", None),
        ]);
        assert_eq!(buffer.len(), 1);
        let batch = buffer.take_all();
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].kind, WatchEventKind::Created);
        assert!(buffer.is_empty());
    }

    #[test]
    fn create_plus_delete_produces_nothing() {
        let mut buffer = buffer();
        buffer.push_all([
            event(WatchEventKind::Created, "tmp.png", None),
            event(WatchEventKind::Removed, "tmp.png", None),
        ]);
        assert!(buffer.is_empty());
        assert!(buffer.take_all().is_empty());
    }

    #[test]
    fn modify_plus_delete_is_one_removal() {
        let mut buffer = buffer();
        buffer.push_all([
            event(WatchEventKind::Modified, "a.png", None),
            event(WatchEventKind::Removed, "a.png", None),
        ]);
        let batch = buffer.take_all();
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].kind, WatchEventKind::Removed);
    }

    #[test]
    fn delete_then_recreate_is_one_create() {
        let mut buffer = buffer();
        buffer.push_all([
            event(WatchEventKind::Removed, "a.png", None),
            event(WatchEventKind::Created, "a.png", None),
        ]);
        let batch = buffer.take_all();
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].kind, WatchEventKind::Created);
    }

    #[test]
    fn rename_chain_collapses_to_one_relocation() {
        let mut buffer = buffer();
        buffer.push_all([
            event(WatchEventKind::Renamed, "b.png", Some("a.png")),
            event(WatchEventKind::Renamed, "c.png", Some("b.png")),
            event(WatchEventKind::Modified, "c.png", None),
        ]);
        let batch = buffer.take_all();
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].kind, WatchEventKind::Renamed);
        assert_eq!(batch[0].path, PathBuf::from("c.png"));
        assert_eq!(batch[0].old_path, Some(PathBuf::from("a.png")));
    }

    #[test]
    fn rename_then_delete_removes_the_source() {
        let mut buffer = buffer();
        buffer.push_all([
            event(WatchEventKind::Renamed, "b.png", Some("a.png")),
            event(WatchEventKind::Removed, "b.png", None),
        ]);
        let batch = buffer.take_all();
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].kind, WatchEventKind::Removed);
        assert_eq!(batch[0].path, PathBuf::from("a.png"));
    }

    #[test]
    fn stale_removal_of_a_rename_source_is_ignored() {
        let mut buffer = buffer();
        buffer.push_all([
            event(WatchEventKind::Renamed, "b.png", Some("a.png")),
            event(WatchEventKind::Removed, "a.png", None),
        ]);
        let batch = buffer.take_all();
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].kind, WatchEventKind::Renamed);
    }

    #[test]
    fn created_then_renamed_becomes_a_create_at_the_destination() {
        let mut buffer = buffer();
        buffer.push_all([
            event(WatchEventKind::Created, "a.png", None),
            event(WatchEventKind::Renamed, "b.png", Some("a.png")),
        ]);
        let batch = buffer.take_all();
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].kind, WatchEventKind::Created);
        assert_eq!(batch[0].path, PathBuf::from("b.png"));
    }

    #[test]
    fn debounce_window_gates_the_batch() {
        let mut buffer = WatchEventBuffer::new(PathBuf::from("lib"), Duration::from_millis(100));
        buffer.push(event(WatchEventKind::Created, "a.png", None));
        let start = Instant::now();
        assert!(!buffer.is_due(start));
        assert!(buffer.take_due(start).is_empty());
        assert_eq!(buffer.len(), 1, "the event must stay buffered");
        let later = start + Duration::from_millis(101);
        assert!(buffer.is_due(later));
        assert_eq!(buffer.take_due(later).len(), 1);
        assert!(buffer.is_empty());
    }

    #[test]
    fn first_pending_event_sets_the_deadline() {
        let mut buffer = WatchEventBuffer::new(PathBuf::from("lib"), Duration::from_millis(100));
        buffer.push(event(WatchEventKind::Created, "a.png", None));
        let first = Instant::now();
        // A later event does not push the deadline forward, so a steady stream of writes still
        // produces a bounded batch.
        buffer.push(event(WatchEventKind::Created, "b.png", None));
        assert!(buffer.is_due(first + Duration::from_millis(101)));
    }

    #[test]
    fn root_for_path_picks_the_longest_prefix() {
        let candidates =
            resolve_roots(&[PathBuf::from("C:/media"), PathBuf::from("C:/media/2024")]);
        let root =
            root_for_path(&candidates, Path::new("C:/media/2024/a.png")).expect("root must match");
        assert_eq!(root, &PathBuf::from("C:/media/2024"));
        assert!(root_for_path(&candidates, Path::new("D:/other/a.png")).is_none());
    }

    #[test]
    fn is_media_event_accepts_rename_sources() {
        assert!(is_media_event(&event(
            WatchEventKind::Renamed,
            "a.txt",
            Some("a.png")
        )));
        assert!(!is_media_event(&event(
            WatchEventKind::Created,
            "notes.txt",
            None
        )));
    }
}
