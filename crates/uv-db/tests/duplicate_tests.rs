use uv_db::{AssetDuplicateRepo, AssetRepo, rusqlite::params};

fn insert_asset(conn: &uv_db::rusqlite::Connection, rel: &str, caption: &str) -> i64 {
    conn.execute(
        "INSERT INTO assets
           (volume_id, rel_path, file_name, kind, size_bytes, mtime_ns, status,
            created_at, updated_at, content_hash, phash, width, height, ai_caption)
         VALUES ('root:E:/x', ?1, ?1, 'photo', 1, 1, 'ready', 1, 1, x'00', 42, 100, 50, ?2)",
        params![rel, caption],
    )
    .expect("insert asset");
    conn.last_insert_rowid()
}

#[test]
fn exact_duplicate_resolves_artifacts_and_copies_the_visual_vector() {
    let conn = uv_db::open_in_memory().expect("in-memory db");
    conn.execute(
        "INSERT INTO volumes (id, label, kind, state) VALUES ('root:E:/x', 'x', 'fixed', 'online')",
        [],
    )
    .expect("volume");
    let canonical = insert_asset(&conn, "a.jpg", "praia");
    let duplicate = insert_asset(&conn, "b.jpg", "");

    conn.execute(
        "INSERT INTO tags (name, kind, created_at) VALUES ('praia', 'auto', 1)",
        [],
    )
    .expect("tag");
    let tag_id = conn.last_insert_rowid();
    conn.execute(
        "INSERT INTO asset_tags (asset_id, tag_id, source, confidence, model_id, created_at)
         VALUES (?1, ?2, 'ai', 0.9, 'test', 1)",
        params![canonical, tag_id],
    )
    .expect("asset tag");
    conn.execute(
        "INSERT INTO derivatives (asset_id, kind, variant, rel_path, created_at)
         VALUES (?1, 'thumb256', 'default', 'aa/bb/a_256.webp', 1)",
        params![canonical],
    )
    .expect("derivative");
    conn.execute(
        "INSERT INTO vec_visual (embedding) VALUES (x'00000000')",
        [],
    )
    .expect("vector");
    let vec_rowid = conn.last_insert_rowid();
    conn.execute(
        "INSERT INTO vec_map
           (space, vec_rowid, ref_kind, ref_id, asset_id, model_id, dim, created_at)
         VALUES ('visual', ?1, 'photo', ?2, ?2, 'test.vision', 1, 1)",
        params![vec_rowid, canonical],
    )
    .expect("vec map");
    conn.execute(
        "INSERT INTO vec_full_blobs (space, vec_rowid, asset_id, model_id, embedding_f16)
         VALUES ('visual', ?1, ?2, 'test.vision', x'0000')",
        params![vec_rowid, canonical],
    )
    .expect("full blob");

    AssetDuplicateRepo::set(&conn, duplicate, canonical, 2).expect("set duplicate");
    assert_eq!(
        AssetDuplicateRepo::canonical_of(&conn, duplicate).expect("canonical"),
        Some(canonical)
    );
    AssetDuplicateRepo::clone_artifacts(&conn, duplicate, canonical).expect("clone");

    let (caption, width, phash): (String, i32, i64) = conn
        .query_row(
            "SELECT ai_caption, width, phash FROM assets WHERE id = ?1",
            params![duplicate],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .expect("duplicate row");
    assert_eq!(caption, "praia");
    assert_eq!(width, 100);
    assert_eq!(phash, 42);

    let tags: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM asset_tags WHERE asset_id = ?1",
            params![duplicate],
            |row| row.get(0),
        )
        .expect("tags");
    assert_eq!(tags, 1);

    let vectors: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM vec_map WHERE asset_id = ?1 AND space = 'visual'",
            params![duplicate],
            |row| row.get(0),
        )
        .expect("vectors");
    assert_eq!(vectors, 1);
    let full_blobs: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM vec_full_blobs WHERE asset_id = ?1",
            params![duplicate],
            |row| row.get(0),
        )
        .expect("full blobs");
    assert_eq!(full_blobs, 1);
}

#[test]
fn duplicate_chains_are_flattened_to_the_root_canonical() {
    let conn = uv_db::open_in_memory().expect("in-memory db");
    conn.execute(
        "INSERT INTO volumes (id, label, kind, state) VALUES ('root:E:/x', 'x', 'fixed', 'online')",
        [],
    )
    .expect("volume");
    let canonical = insert_asset(&conn, "canonical.jpg", "praia");
    let middle = insert_asset(&conn, "middle.jpg", "");
    let leaf = insert_asset(&conn, "leaf.jpg", "");

    // Simulates rows written by an older build that allowed chains.
    conn.execute(
        "INSERT INTO asset_duplicates (asset_id, canonical_id, created_at)
         VALUES (?1, ?2, 1), (?2, ?3, 1)",
        params![leaf, middle, canonical],
    )
    .expect("legacy chain");

    assert_eq!(
        AssetDuplicateRepo::canonical_of(&conn, leaf).expect("canonical"),
        Some(canonical)
    );
    let map = AssetDuplicateRepo::canonical_map(&conn).expect("map");
    assert_eq!(map.get(&leaf), Some(&canonical));
    assert_eq!(map.get(&middle), Some(&canonical));

    // New links are stored against the root, never against the middle row.
    AssetDuplicateRepo::set(&conn, middle, leaf, 2).expect("set");
    let stored: i64 = conn
        .query_row(
            "SELECT canonical_id FROM asset_duplicates WHERE asset_id = ?1",
            params![middle],
            |row| row.get(0),
        )
        .expect("stored canonical");
    assert_eq!(stored, canonical);
}

#[test]
fn deleting_a_canonical_asset_removes_links_that_would_block_the_fk() {
    let conn = uv_db::open_in_memory().expect("in-memory db");
    conn.execute(
        "INSERT INTO volumes (id, label, kind, state) VALUES ('root:E:/x', 'x', 'fixed', 'online')",
        [],
    )
    .expect("volume");
    let canonical = insert_asset(&conn, "canonical.jpg", "praia");
    let duplicate = insert_asset(&conn, "duplicate.jpg", "");
    AssetDuplicateRepo::set(&conn, duplicate, canonical, 1).expect("set duplicate");

    // `asset_duplicates.canonical_id` is ON DELETE RESTRICT; deleting a root/canonical asset must
    // clear the link instead of failing with FOREIGN KEY constraint failed.
    AssetRepo::delete(&conn, canonical).expect("delete canonical");
    let links: i64 = conn
        .query_row("SELECT COUNT(*) FROM asset_duplicates", [], |row| {
            row.get(0)
        })
        .expect("count links");
    assert_eq!(links, 0);
    let remaining: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM assets WHERE id = ?1",
            params![duplicate],
            |row| row.get(0),
        )
        .expect("duplicate survives");
    assert_eq!(remaining, 1);
}

#[test]
fn duplicate_cycles_are_rejected_instead_of_looping() {
    let conn = uv_db::open_in_memory().expect("in-memory db");
    conn.execute(
        "INSERT INTO volumes (id, label, kind, state) VALUES ('root:E:/x', 'x', 'fixed', 'online')",
        [],
    )
    .expect("volume");
    let first = insert_asset(&conn, "first.jpg", "");
    let second = insert_asset(&conn, "second.jpg", "");
    conn.execute(
        "INSERT INTO asset_duplicates (asset_id, canonical_id, created_at)
         VALUES (?1, ?2, 1), (?2, ?1, 1)",
        params![first, second],
    )
    .expect("cycle rows");

    assert!(AssetDuplicateRepo::canonical_of(&conn, first).is_err());
    assert!(AssetDuplicateRepo::canonical_map(&conn).is_err());
}
