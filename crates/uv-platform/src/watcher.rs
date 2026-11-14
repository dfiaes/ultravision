use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};

use notify::event::{ModifyKind, RenameMode};
use notify::{Config, Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use uv_core::{FileWatcher, UvError, WatchEvent, WatchEventKind, WatchSession};

/// Filesystem watcher factory backed by `notify::RecommendedWatcher`.
#[derive(Debug, Default, Clone)]
pub struct NotifyFileWatcher;

impl NotifyFileWatcher {
    pub fn new() -> Self {
        Self
    }
}

impl FileWatcher for NotifyFileWatcher {
    fn watch(&self, roots: &[PathBuf]) -> Result<Box<dyn WatchSession>, UvError> {
        let (tx, rx) = mpsc::channel();
        let mut watcher = RecommendedWatcher::new(
            move |res: notify::Result<Event>| {
                let _ = tx.send(res);
            },
            Config::default(),
        )
        .map_err(|e| UvError::Platform(format!("falha ao criar watcher: {e}")))?;

        for root in roots {
            watcher.watch(root, RecursiveMode::Recursive).map_err(|e| {
                UvError::Platform(format!("falha ao observar {}: {e}", root.display()))
            })?;
        }

        Ok(Box::new(NotifyWatchSession {
            watcher: Some(watcher),
            rx,
            stopped: false,
        }))
    }
}

/// Active `notify` watch session that coalesces events on each `poll_events` call.
pub struct NotifyWatchSession {
    watcher: Option<RecommendedWatcher>,
    rx: Receiver<notify::Result<Event>>,
    stopped: bool,
}

impl WatchSession for NotifyWatchSession {
    fn poll_events(&mut self) -> Result<Vec<WatchEvent>, UvError> {
        if self.stopped {
            return Ok(Vec::new());
        }

        let mut raw_events = Vec::new();
        while let Ok(res) = self.rx.try_recv() {
            match res {
                Ok(ev) => raw_events.push(ev),
                Err(e) => {
                    tracing::warn!("erro no watcher de arquivos: {e}");
                }
            }
        }

        Ok(coalesce_notify_events(raw_events))
    }

    fn stop(&mut self) -> Result<(), UvError> {
        self.stopped = true;
        self.watcher.take();
        Ok(())
    }
}

fn coalesce_notify_events(raw_events: Vec<Event>) -> Vec<WatchEvent> {
    let mut out: Vec<WatchEvent> = Vec::new();
    let mut pending_rename_from: Option<PathBuf> = None;

    for ev in raw_events {
        match ev.kind {
            EventKind::Create(_) => {
                for p in ev.paths {
                    push_coalesced(&mut out, WatchEventKind::Created, p, None);
                }
            }
            EventKind::Remove(_) => {
                for p in ev.paths {
                    push_coalesced(&mut out, WatchEventKind::Removed, p, None);
                }
            }
            EventKind::Modify(ModifyKind::Name(RenameMode::Both)) => {
                if ev.paths.len() >= 2 {
                    let old_p = ev.paths[0].clone();
                    let new_p = ev.paths[1].clone();
                    push_coalesced(&mut out, WatchEventKind::Renamed, new_p, Some(old_p));
                }
            }
            EventKind::Modify(ModifyKind::Name(RenameMode::From)) => {
                if let Some(prev) = pending_rename_from.take() {
                    push_coalesced(&mut out, WatchEventKind::Removed, prev, None);
                }
                pending_rename_from = ev.paths.into_iter().next();
            }
            EventKind::Modify(ModifyKind::Name(RenameMode::To)) => {
                if let Some(new_p) = ev.paths.into_iter().next() {
                    if let Some(old_p) = pending_rename_from.take() {
                        push_coalesced(&mut out, WatchEventKind::Renamed, new_p, Some(old_p));
                    } else {
                        push_coalesced(&mut out, WatchEventKind::Created, new_p, None);
                    }
                }
            }
            EventKind::Modify(_) => {
                for p in ev.paths {
                    push_coalesced(&mut out, WatchEventKind::Modified, p, None);
                }
            }
            _ => {}
        }
    }

    if let Some(leftover) = pending_rename_from {
        push_coalesced(&mut out, WatchEventKind::Removed, leftover, None);
    }

    deduplicate_events(out)
}

fn push_coalesced(
    out: &mut Vec<WatchEvent>,
    kind: WatchEventKind,
    path: PathBuf,
    old_path: Option<PathBuf>,
) {
    out.push(WatchEvent {
        kind,
        path,
        old_path,
    });
}

fn deduplicate_events(events: Vec<WatchEvent>) -> Vec<WatchEvent> {
    let mut index_by_path: HashMap<PathBuf, usize> = HashMap::new();
    let mut deduped: Vec<WatchEvent> = Vec::with_capacity(events.len());

    for ev in events {
        if ev.kind == WatchEventKind::Renamed {
            let idx = deduped.len();
            index_by_path.insert(ev.path.clone(), idx);
            deduped.push(ev);
            continue;
        }

        if let Some(&idx) = index_by_path.get(&ev.path) {
            let existing = &mut deduped[idx];
            match (existing.kind, ev.kind) {
                (WatchEventKind::Created, WatchEventKind::Modified) => {
                    // Creating and immediately modifying in the same batch remains Created.
                }
                (WatchEventKind::Modified, WatchEventKind::Modified)
                | (WatchEventKind::Created, WatchEventKind::Created)
                | (WatchEventKind::Removed, WatchEventKind::Removed) => {}
                _ => {
                    existing.kind = ev.kind;
                    existing.old_path = ev.old_path;
                }
            }
        } else {
            let idx = deduped.len();
            index_by_path.insert(ev.path.clone(), idx);
            deduped.push(ev);
        }
    }

    deduped
}
