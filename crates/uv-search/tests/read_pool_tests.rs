//! UV2-36b — the search orchestrator hydrates through the index's read-only pool.
//!
//! Covers the two guarantees that matter for the search path:
//!
//! - a file-backed search (through [`SearchRuntime`] or a direct [`SqliteVecIndex::open`]) drives
//!   its reads through [`uv_db::ReadPool`] (`checkouts > 0`) and still returns a search while the
//!   writer actor commits 100+ bulk inserts;
//! - a pooled search produces exactly the same [`SearchOutput`] as the single-connection
//!   (`:memory:`) path.

use std::path::PathBuf;
use std::sync::mpsc;
use std::sync::{Arc, Barrier};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, params};
use uv_core::{
    AssetFilter, AssetId, RefKind, SearchMode, SearchRequest, Space, TextRole, UvError, VectorItem,
    model_ids,
};
use uv_db::{DbWriterActor, NewVectorEntry, SearchRepo, SqliteResultExt, WriterConfig};
use uv_index::{SqliteVecIndex, encode_f16_slice};
use uv_ml::EmbeddingGemma2Embedder;
use uv_search::{SearchOrchestrator, SearchRuntime, SearchRuntimeOptions};

struct TempDbDir(PathBuf);

impl TempDbDir {
    fn new(name: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("uv_search_read_pool_{name}_{nanos}"));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn db_path(&self) -> PathBuf {
        self.0.join("library.db")
    }
}

impl Drop for TempDbDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn insert_volume(conn: &Connection) -> Result<(), UvError> {
    conn.execute(
        "INSERT OR IGNORE INTO volumes (id, label, kind) VALUES ('v1', 'Test', 'fixed')",
        [],
    )
    .map_db()?;
    Ok(())
}

fn insert_asset(conn: &Connection, rel_path: &str) -> Result<AssetId, UvError> {
    insert_volume(conn)?;
    conn.execute(
        "INSERT INTO assets
           (volume_id, rel_path, file_name, kind, size_bytes, mtime_ns, status,
            created_at, updated_at)
         VALUES ('v1', ?1, ?1, 'photo', 1, 1, 'ready', 1, 1)",
        params![rel_path],
    )
    .map_db()?;
    Ok(conn.last_insert_rowid())
}

fn embed_search_vector(
    embedder: &EmbeddingGemma2Embedder,
    text: &str,
) -> (Vec<u8>, usize, Vec<f32>) {
    let mat = embedder
        .embed_text_with_title(text, TextRole::Query, None)
        .unwrap();
    let dim = mat.search_i8.dim;
    let data = mat.search_i8.data;
    let full = mat.full_f32.to_f32_vec().unwrap();
    (data, dim, full)
}

/// Seeds the same catalog/vectors into any index (pooled or not).
fn seed_index(index: &SqliteVecIndex, embedder: &EmbeddingGemma2Embedder, texts: &[&str]) {
    let asset_ids = index
        .with_conn(|conn| {
            insert_volume(conn)?;
            let mut ids = Vec::with_capacity(texts.len());
            for i in 0..texts.len() {
                ids.push(insert_asset(conn, &format!("asset_{i}.jpg"))?);
            }
            Ok(ids)
        })
        .unwrap();

    for (asset, text) in asset_ids.iter().copied().zip(texts) {
        let (data, dim, full) = embed_search_vector(embedder, text);
        let item = VectorItem {
            space: Space::Visual,
            model: model_ids::EMBED_GEMMA2_VISION,
            dim,
            data,
            ref_kind: RefKind::Photo,
            ref_id: Some(asset),
            asset,
            scene: None,
            frame: None,
            ts_ms: None,
        };
        index
            .upsert_with_full_blobs(&[(&item, Some(full.as_slice()))])
            .unwrap();
    }
}

fn request(query: &str) -> SearchRequest {
    SearchRequest {
        query: query.to_owned(),
        mode: SearchMode::Fast,
        filters: AssetFilter::default(),
        limit: 10,
        group_into_moments: true,
    }
}

#[test]
fn pooled_and_single_connection_searches_return_identical_output() {
    const TEXTS: &[&str] = &[
        "cachorro na praia",
        "montanha coberta de neve",
        "carro vermelho na rua",
        "gato dormindo no sofa",
        "ponte iluminada a noite",
    ];

    let embedder = Arc::new(EmbeddingGemma2Embedder::default());
    let in_memory = Arc::new(SqliteVecIndex::in_memory().unwrap());
    assert!(in_memory.read_pool().is_none());
    seed_index(&in_memory, &embedder, TEXTS);

    let tmp = TempDbDir::new("parity");
    let file = Arc::new(SqliteVecIndex::open(tmp.db_path()).unwrap());
    assert!(file.read_pool().is_some());
    seed_index(&file, &embedder, TEXTS);

    let single = SearchOrchestrator::new(Arc::clone(&in_memory), Arc::clone(&embedder), None);
    let pooled = SearchOrchestrator::new(Arc::clone(&file), Arc::clone(&embedder), None);

    let req = request("cachorro na praia");
    let single_output = single.search_sync(&req).unwrap();
    let pooled_output = pooled.search_sync(&req).unwrap();

    assert_eq!(single_output, pooled_output);
    assert_eq!(
        single.hydration_rows_loaded(),
        pooled.hydration_rows_loaded()
    );
    assert!(
        !pooled_output.is_empty(),
        "the pooled search must return the seeded visual hit"
    );
    assert!(
        file.read_pool().unwrap().stats().checkouts > 0,
        "the pooled search must have hydrated through the read pool"
    );
}

#[test]
fn search_during_actor_bulk_inserts_uses_the_read_pool() {
    const INSERTIONS: usize = 130;

    let tmp = TempDbDir::new("during_ingest");
    let db = tmp.db_path();
    let handle = DbWriterActor::spawn(
        &db,
        WriterConfig {
            bulk_batch_max: 1,
            bulk_batch_window: Duration::from_millis(1),
            ..WriterConfig::default()
        },
    )
    .unwrap();

    let embedder = Arc::new(EmbeddingGemma2Embedder::default());
    let (data, dim, full) = embed_search_vector(&embedder, "cachorro na praia");
    let seed_asset = handle
        .write_bulk(move |conn| {
            let asset = insert_asset(conn, "seed.jpg")?;
            let entry = NewVectorEntry {
                space: Space::Visual,
                embedding: data,
                ref_kind: RefKind::Photo,
                ref_id: Some(asset),
                asset_id: asset,
                scene_id: None,
                frame_id: None,
                ts_ms: None,
                model_id: model_ids::EMBED_GEMMA2_VISION.as_str().to_owned(),
                dim: i32::try_from(dim).expect("dim fits i32"),
                created_at: uv_db::now_unix_ms(),
                full_blob_f16: Some(encode_f16_slice(&full)),
            };
            SearchRepo::insert_vector_in_generation(conn, &entry, Some(1))?;
            Ok(asset)
        })
        .unwrap();

    let index = Arc::new(SqliteVecIndex::open(&db).unwrap());
    let orchestrator = SearchOrchestrator::new(Arc::clone(&index), Arc::clone(&embedder), None);

    let barrier = Arc::new(Barrier::new(2));
    let (first_insert_tx, first_insert_rx) = mpsc::sync_channel(1);
    let writer_handle = handle.clone();
    let writer_barrier = Arc::clone(&barrier);
    let writer = std::thread::spawn(move || {
        writer_barrier.wait();
        for i in 0..INSERTIONS {
            writer_handle
                .write_bulk(move |conn| {
                    insert_asset(conn, &format!("bulk_{i}.jpg"))?;
                    Ok(())
                })
                .expect("bulk insert");
            if i == 0 {
                let _ = first_insert_tx.send(());
            }
        }
    });

    barrier.wait();
    first_insert_rx
        .recv_timeout(Duration::from_secs(60))
        .expect("the actor must commit its first bulk insert");

    // The writer still has 129 inserts queued/committing: this search must finish anyway.
    let output = orchestrator
        .search_sync(&request("cachorro na praia"))
        .unwrap();

    assert_eq!(
        output.first().map(|moment| moment.asset),
        Some(seed_asset),
        "the seeded asset must still rank first"
    );

    writer.join().expect("writer thread");

    let stats = index.read_pool().unwrap().stats();
    assert!(
        stats.checkouts > 0,
        "search hydration must check out pooled readers: {stats:?}"
    );
    assert!(
        orchestrator.hydration_rows_loaded() > 0,
        "the search must have hydrated at least the seeded asset"
    );

    // Pooled and single-connection reads agree after the writes settle.
    let pooled_total = index
        .with_read_conn(|conn| {
            conn.query_row("SELECT COUNT(*) FROM assets", [], |row| {
                row.get::<_, i64>(0)
            })
            .map_db()
        })
        .unwrap();
    assert_eq!(pooled_total, INSERTIONS as i64 + 1);

    handle.shutdown().unwrap();
}

#[test]
fn search_runtime_opens_the_index_with_a_read_pool() {
    let tmp = TempDbDir::new("runtime");
    let db = tmp.db_path();
    SqliteVecIndex::open(&db).expect("create library db");

    let runtime = SearchRuntime::open(&db, SearchRuntimeOptions::default()).expect("runtime");
    assert!(
        runtime.index().read_pool().is_some(),
        "SearchRuntime must open the index with a read pool"
    );
}
