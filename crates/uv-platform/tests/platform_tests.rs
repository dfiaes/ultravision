use std::fs;
use std::path::PathBuf;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use uv_core::{
    FileWatcher, ShellIntegration, TrayState, VolumeProvider, WatchEvent, WatchEventKind,
};
use uv_platform::{NotifyFileWatcher, WindowsShellIntegration, WindowsVolumeProvider};

fn make_temp_dir(prefix: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!(
        "uv-platform-{prefix}-{}-{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn poll_until(
    session: &mut dyn uv_core::WatchSession,
    timeout: Duration,
    mut pred: impl FnMut(&[WatchEvent]) -> bool,
) -> Vec<WatchEvent> {
    let deadline = Instant::now() + timeout;
    let mut collected = Vec::new();
    while Instant::now() < deadline {
        let batch = session.poll_events().expect("poll_events");
        if !batch.is_empty() {
            collected.extend(batch);
            if pred(&collected) {
                return collected;
            }
        }
        thread::sleep(Duration::from_millis(40));
    }
    collected
}

#[test]
fn volume_enumerate_and_identify_local_dir() {
    let provider = WindowsVolumeProvider::new();
    let volumes = provider.enumerate().expect("enumerate volumes");
    assert!(!volumes.is_empty(), "expected at least one mounted volume");

    let temp_dir = make_temp_dir("vol");
    let identified = provider.identify(&temp_dir).expect("identify temp_dir");
    assert!(identified.mount_path.is_some());

    // `.uv-volume` marker overrides the volume ID deterministically.
    let marker_uuid =
        WindowsVolumeProvider::ensure_volume_marker(&temp_dir).expect("ensure_volume_marker");
    let re_identified = provider
        .identify(&temp_dir)
        .expect("re-identify with .uv-volume");
    assert_eq!(re_identified.id, marker_uuid);

    let _ = fs::remove_dir_all(&temp_dir);
}

#[test]
fn file_watcher_detects_create_modify_rename_delete() {
    let dir = make_temp_dir("watch");
    let watcher = NotifyFileWatcher::new();
    let mut session = watcher.watch(std::slice::from_ref(&dir)).expect("watch");

    // Give the OS watcher a brief moment to register.
    thread::sleep(Duration::from_millis(120));

    let file_a = dir.join("sample.txt");
    fs::write(&file_a, b"hello").expect("write file_a");

    let events = poll_until(&mut *session, Duration::from_secs(3), |evs| {
        evs.iter()
            .any(|e| e.path == file_a && e.kind == WatchEventKind::Created)
    });
    assert!(
        events
            .iter()
            .any(|e| e.path == file_a && e.kind == WatchEventKind::Created),
        "expected Created event for {:?}, got {:?}",
        file_a,
        events
    );

    // Modify
    fs::write(&file_a, b"hello world!").expect("modify file_a");
    let events = poll_until(&mut *session, Duration::from_secs(3), |evs| {
        evs.iter()
            .any(|e| e.path == file_a && e.kind == WatchEventKind::Modified)
    });
    assert!(
        events
            .iter()
            .any(|e| e.path == file_a && e.kind == WatchEventKind::Modified),
        "expected Modified event for {:?}, got {:?}",
        file_a,
        events
    );

    // Rename
    let file_b = dir.join("renamed.txt");
    fs::rename(&file_a, &file_b).expect("rename file_a -> file_b");
    let events = poll_until(&mut *session, Duration::from_secs(3), |evs| {
        evs.iter().any(|e| {
            (e.kind == WatchEventKind::Renamed && e.path == file_b)
                || (e.kind == WatchEventKind::Created && e.path == file_b)
        })
    });
    assert!(
        events.iter().any(|e| e.path == file_b),
        "expected rename/create event for {:?}, got {:?}",
        file_b,
        events
    );

    // Delete
    fs::remove_file(&file_b).expect("remove file_b");
    let events = poll_until(&mut *session, Duration::from_secs(3), |evs| {
        evs.iter()
            .any(|e| e.path == file_b && e.kind == WatchEventKind::Removed)
    });
    assert!(
        events
            .iter()
            .any(|e| e.path == file_b && e.kind == WatchEventKind::Removed),
        "expected Removed event for {:?}, got {:?}",
        file_b,
        events
    );

    session.stop().expect("stop watcher");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn single_instance_guard_blocks_duplicate_until_dropped() {
    let shell = WindowsShellIntegration::new();
    let unique_id = format!(
        "test-guard-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    );

    let guard = shell
        .single_instance(&unique_id)
        .expect("first single_instance must succeed");
    let second = shell.single_instance(&unique_id);
    assert!(
        second.is_err(),
        "second single_instance while guard is active must fail"
    );

    drop(guard);

    let third = shell.single_instance(&unique_id);
    assert!(
        third.is_ok(),
        "single_instance after dropping guard must succeed"
    );
}

#[test]
fn tray_state_updates() {
    let shell = WindowsShellIntegration::new();
    assert_eq!(shell.tray_state(), TrayState::Idle);

    shell
        .set_tray(TrayState::Indexing {
            done: 12,
            total: 100,
        })
        .expect("set_tray indexing");
    assert_eq!(
        shell.tray_state(),
        TrayState::Indexing {
            done: 12,
            total: 100
        }
    );

    shell.set_tray(TrayState::Paused).expect("set_tray paused");
    assert_eq!(shell.tray_state(), TrayState::Paused);
}
