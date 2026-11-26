use crate::error::{OptionalExt, SqliteResultExt, now_unix_ms, with_savepoint};
use crate::repos::asset::vec_table_name;
use crate::repos::index_generation::IndexGenerationRepo;
use crate::repos::space_journal::{SpaceJournalOperation, SpaceJournalRepo, VectorTombstone};
use rusqlite::{Connection, Transaction, TransactionBehavior, params, types::Value};
use uv_core::{
    AssetId, FrameId, OcrBlockId, RefKind, SceneId, SearchMode, SegmentId, Space, TsMs, UvError,
};

#[derive(Clone, Debug, PartialEq)]
pub struct NewTranscriptWord {
    pub start_ms: TsMs,
    pub end_ms: TsMs,
    pub word: String,
    pub prob: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct NewTranscriptSegment {
    pub asset_id: AssetId,
    pub scene_id: Option<SceneId>,
    pub start_ms: TsMs,
    pub end_ms: TsMs,
    pub text: String,
    pub lang: Option<String>,
    pub speaker_label: Option<String>,
    pub avg_logprob: Option<f64>,
    pub no_speech_prob: Option<f64>,
    pub model_id: String,
    pub created_at: i64,
    pub words: Vec<NewTranscriptWord>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct NewOcrBlock {
    pub asset_id: AssetId,
    pub scene_id: Option<SceneId>,
    pub frame_id: Option<FrameId>,
    pub ts_ms: TsMs,
    pub x1: f64,
    pub y1: f64,
    pub x2: f64,
    pub y2: f64,
    pub text: String,
    pub confidence: Option<f64>,
    pub lang: Option<String>,
    pub model_id: String,
    pub created_at: i64,
}

/// One stored OCR text block, as read back for a catalog asset (F2.14).
#[derive(Clone, Debug, PartialEq)]
pub struct OcrBlockRecord {
    pub id: OcrBlockId,
    pub asset_id: AssetId,
    pub ts_ms: TsMs,
    pub x1: f64,
    pub y1: f64,
    pub x2: f64,
    pub y2: f64,
    pub text: String,
    pub confidence: Option<f64>,
    pub lang: Option<String>,
    pub model_id: String,
}

/// One stored ASR transcript segment, as read back for a catalog asset (F2.14).
///
/// `transcript_words` is not part of the record: the app snippet has no word field, so the store
/// never reconstructs the per-word timing it cannot represent.
#[derive(Clone, Debug, PartialEq)]
pub struct TranscriptSegmentRecord {
    pub id: SegmentId,
    pub asset_id: AssetId,
    pub start_ms: TsMs,
    pub end_ms: TsMs,
    pub text: String,
    pub lang: Option<String>,
    pub model_id: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AssetFtsHit {
    pub asset_id: AssetId,
    pub bm25_rank: f64,
    pub file_name: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TranscriptFtsHit {
    pub segment_id: SegmentId,
    pub asset_id: AssetId,
    pub scene_id: Option<SceneId>,
    pub start_ms: TsMs,
    pub end_ms: TsMs,
    pub text: String,
    pub bm25_rank: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct OcrFtsHit {
    pub block_id: OcrBlockId,
    pub asset_id: AssetId,
    pub scene_id: Option<SceneId>,
    pub ts_ms: TsMs,
    pub text: String,
    pub bm25_rank: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct NewVectorEntry {
    pub space: Space,
    pub embedding: Vec<u8>,
    pub ref_kind: RefKind,
    pub ref_id: Option<i64>,
    pub asset_id: AssetId,
    pub scene_id: Option<SceneId>,
    pub frame_id: Option<FrameId>,
    pub ts_ms: Option<TsMs>,
    pub model_id: String,
    pub dim: i32,
    pub created_at: i64,
    pub full_blob_f16: Option<Vec<u8>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoredVectorRow {
    pub vec_rowid: i64,
    pub asset_id: AssetId,
    pub scene_id: Option<SceneId>,
    pub frame_id: Option<FrameId>,
    pub ts_ms: Option<TsMs>,
    pub ref_kind: RefKind,
    pub ref_id: Option<i64>,
    pub model_id: String,
    pub dim: i32,
    pub embedding: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NewSearchEvent {
    pub query: String,
    pub filters_json: Option<String>,
    pub mode: SearchMode,
    pub planner: String,
    pub result_count: Option<i32>,
    pub latency_ms: Option<i64>,
    pub created_at: i64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct NewSearchImpression {
    pub event_id: i64,
    pub asset_id: AssetId,
    pub ts_ms: Option<TsMs>,
    pub rank: i32,
    pub score: Option<f64>,
    pub channel: Option<String>,
    pub clicked: bool,
    pub dwell_ms: Option<i64>,
    pub feedback: Option<String>,
}

const INSERT_SEARCH_IMPRESSION_SQL: &str = "
    INSERT INTO search_impressions (event_id, asset_id, ts_ms, rank, score, channel, clicked, dwell_ms, feedback)
    VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
";

pub struct SearchRepo;

impl SearchRepo {
    /// Inserts or updates a transcript segment (with optional `scene_id` FK), its words, and `transcript_fts`.
    pub fn insert_transcript_segment(
        conn: &Connection,
        seg: &NewTranscriptSegment,
    ) -> Result<SegmentId, UvError> {
        Self::insert_transcript_segment_impl(conn, seg, true)
    }

    /// Inserts or updates a transcript segment **without** touching `transcript_fts` (F2.14).
    ///
    /// Used for artifacts that are stored but must stay out of search/ranking, such as legacy rows
    /// imported with `legacy_unverified` provenance.
    pub fn insert_transcript_segment_quarantined(
        conn: &Connection,
        seg: &NewTranscriptSegment,
    ) -> Result<SegmentId, UvError> {
        Self::insert_transcript_segment_impl(conn, seg, false)
    }

    /// Lists the transcript segments of one asset ordered by `start_ms, id` (F2.14).
    pub fn list_transcript_segments_for_asset(
        conn: &Connection,
        asset_id: AssetId,
    ) -> Result<Vec<TranscriptSegmentRecord>, UvError> {
        let mut stmt = conn
            .prepare(
                "
                SELECT id, asset_id, start_ms, end_ms, text, lang, model_id
                FROM transcript_segments WHERE asset_id = ?1 ORDER BY start_ms, id
                ",
            )
            .map_db()?;
        let rows = stmt
            .query_map(params![asset_id], |r| {
                Ok(TranscriptSegmentRecord {
                    id: r.get(0)?,
                    asset_id: r.get(1)?,
                    start_ms: r.get(2)?,
                    end_ms: r.get(3)?,
                    text: r.get(4)?,
                    lang: r.get(5)?,
                    model_id: r.get(6)?,
                })
            })
            .map_db()?
            .collect::<Result<Vec<_>, _>>()
            .map_db()?;
        Ok(rows)
    }

    /// Deletes every transcript segment of one asset, its words and its `transcript_fts` rows.
    ///
    /// The FTS table has no foreign key, so it must be cleared explicitly before the segment rows
    /// go away (rowids are reused by SQLite). Returns the number of deleted segments.
    pub fn delete_transcript_segments_for_asset(
        conn: &Connection,
        asset_id: AssetId,
    ) -> Result<usize, UvError> {
        with_savepoint(conn, "transcript_delete_asset", || {
            conn.execute(
                "DELETE FROM transcript_fts
                 WHERE rowid IN (SELECT id FROM transcript_segments WHERE asset_id = ?1)",
                params![asset_id],
            )
            .map_db()?;
            conn.execute(
                "DELETE FROM transcript_words
                 WHERE segment_id IN (SELECT id FROM transcript_segments WHERE asset_id = ?1)",
                params![asset_id],
            )
            .map_db()?;
            conn.execute(
                "DELETE FROM transcript_segments WHERE asset_id = ?1",
                params![asset_id],
            )
            .map_db()
        })
    }

    /// Inserts an OCR block (with optional `scene_id` FK) and syncs `ocr_fts` atomically.
    pub fn insert_ocr_block(conn: &Connection, block: &NewOcrBlock) -> Result<OcrBlockId, UvError> {
        Self::insert_ocr_block_impl(conn, block, true)
    }

    /// Inserts an OCR block **without** touching `ocr_fts` (F2.14).
    ///
    /// `ocr_blocks` has no natural unique key, so callers that re-import or re-save an asset must
    /// call [`SearchRepo::delete_ocr_blocks_for_asset`] first; this function only inserts.
    pub fn insert_ocr_block_quarantined(
        conn: &Connection,
        block: &NewOcrBlock,
    ) -> Result<OcrBlockId, UvError> {
        Self::insert_ocr_block_impl(conn, block, false)
    }

    /// Lists the OCR blocks of one asset ordered by `ts_ms, id` (F2.14).
    pub fn list_ocr_blocks_for_asset(
        conn: &Connection,
        asset_id: AssetId,
    ) -> Result<Vec<OcrBlockRecord>, UvError> {
        let mut stmt = conn
            .prepare(
                "
                SELECT id, asset_id, ts_ms, x1, y1, x2, y2, text, confidence, lang, model_id
                FROM ocr_blocks WHERE asset_id = ?1 ORDER BY ts_ms, id
                ",
            )
            .map_db()?;
        let rows = stmt
            .query_map(params![asset_id], |r| {
                Ok(OcrBlockRecord {
                    id: r.get(0)?,
                    asset_id: r.get(1)?,
                    ts_ms: r.get(2)?,
                    x1: r.get(3)?,
                    y1: r.get(4)?,
                    x2: r.get(5)?,
                    y2: r.get(6)?,
                    text: r.get(7)?,
                    confidence: r.get(8)?,
                    lang: r.get(9)?,
                    model_id: r.get(10)?,
                })
            })
            .map_db()?
            .collect::<Result<Vec<_>, _>>()
            .map_db()?;
        Ok(rows)
    }

    /// Deletes every OCR block of one asset and its `ocr_fts` rows (F2.14).
    ///
    /// `ocr_fts` is a plain FTS5 table keyed by block id, so it must be cleared before the rows are
    /// removed; otherwise a reused rowid would make an old text searchable. Returns the number of
    /// deleted blocks.
    pub fn delete_ocr_blocks_for_asset(
        conn: &Connection,
        asset_id: AssetId,
    ) -> Result<usize, UvError> {
        with_savepoint(conn, "ocr_delete_asset", || {
            conn.execute(
                "DELETE FROM ocr_fts
                 WHERE rowid IN (SELECT id FROM ocr_blocks WHERE asset_id = ?1)",
                params![asset_id],
            )
            .map_db()?;
            conn.execute(
                "DELETE FROM ocr_blocks WHERE asset_id = ?1",
                params![asset_id],
            )
            .map_db()
        })
    }

    fn insert_transcript_segment_impl(
        conn: &Connection,
        seg: &NewTranscriptSegment,
        with_fts: bool,
    ) -> Result<SegmentId, UvError> {
        with_savepoint(conn, "transcript_insert", || {
            conn.execute(
                "
                INSERT INTO transcript_segments (
                  asset_id, scene_id, start_ms, end_ms, text, lang, speaker_label, avg_logprob, no_speech_prob, model_id, created_at
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
                ON CONFLICT(asset_id, start_ms, end_ms, model_id) DO UPDATE SET
                  scene_id = COALESCE(excluded.scene_id, transcript_segments.scene_id),
                  text = excluded.text,
                  lang = excluded.lang,
                  speaker_label = excluded.speaker_label,
                  avg_logprob = excluded.avg_logprob,
                  no_speech_prob = excluded.no_speech_prob
                ",
                params![
                    seg.asset_id,
                    seg.scene_id,
                    seg.start_ms,
                    seg.end_ms,
                    seg.text,
                    seg.lang,
                    seg.speaker_label,
                    seg.avg_logprob,
                    seg.no_speech_prob,
                    seg.model_id,
                    seg.created_at,
                ],
            )
            .map_db()?;

            let seg_id: SegmentId = conn
                .query_row(
                    "
                    SELECT id FROM transcript_segments
                    WHERE asset_id = ?1 AND start_ms = ?2 AND end_ms = ?3 AND model_id = ?4
                    ",
                    params![seg.asset_id, seg.start_ms, seg.end_ms, seg.model_id],
                    |r| r.get(0),
                )
                .map_db()?;

            conn.execute(
                "DELETE FROM transcript_words WHERE segment_id = ?1",
                params![seg_id],
            )
            .map_db()?;
            for w in &seg.words {
                conn.execute(
                    "
                    INSERT INTO transcript_words (segment_id, start_ms, end_ms, word, prob)
                    VALUES (?1, ?2, ?3, ?4, ?5)
                    ",
                    params![seg_id, w.start_ms, w.end_ms, w.word, w.prob],
                )
                .map_db()?;
            }

            // A quarantined segment must not be searchable, and a reused rowid could inherit an
            // older row's text, so the FTS row is always cleared first.
            conn.execute(
                "DELETE FROM transcript_fts WHERE rowid = ?1",
                params![seg_id],
            )
            .map_db()?;
            if with_fts {
                conn.execute(
                    "INSERT INTO transcript_fts (rowid, text) VALUES (?1, ?2)",
                    params![seg_id, seg.text],
                )
                .map_db()?;
            }

            Ok(seg_id)
        })
    }

    fn insert_ocr_block_impl(
        conn: &Connection,
        block: &NewOcrBlock,
        with_fts: bool,
    ) -> Result<OcrBlockId, UvError> {
        with_savepoint(conn, "ocr_insert", || {
            conn.execute(
                "
                INSERT INTO ocr_blocks (
                  asset_id, scene_id, frame_id, ts_ms, x1, y1, x2, y2, text, confidence, lang, model_id, created_at
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)
                ",
                params![
                    block.asset_id,
                    block.scene_id,
                    block.frame_id,
                    block.ts_ms,
                    block.x1,
                    block.y1,
                    block.x2,
                    block.y2,
                    block.text,
                    block.confidence,
                    block.lang,
                    block.model_id,
                    block.created_at,
                ],
            )
            .map_db()?;

            let block_id = conn.last_insert_rowid();
            if with_fts {
                conn.execute(
                    "INSERT INTO ocr_fts (rowid, text) VALUES (?1, ?2)",
                    params![block_id, block.text],
                )
                .map_db()?;
            }

            Ok(block_id)
        })
    }

    /// Searches `asset_fts` (file_name, note, tags, people, place) using accent-insensitive FTS5.
    pub fn search_asset_fts(
        conn: &Connection,
        raw_query: &str,
        limit: usize,
    ) -> Result<Vec<AssetFtsHit>, UvError> {
        let Some(fts_query) = sanitize_fts5_query(raw_query) else {
            return Ok(Vec::new());
        };
        let mut stmt = conn
            .prepare(
                "
                SELECT af.rowid, bm25(asset_fts) AS rank, a.file_name
                FROM asset_fts af
                JOIN assets a ON a.id = af.rowid
                WHERE asset_fts MATCH ?1
                ORDER BY rank ASC
                LIMIT ?2
                ",
            )
            .map_db()?;

        let rows = stmt
            .query_map(params![fts_query, limit as i64], |r| {
                Ok(AssetFtsHit {
                    asset_id: r.get(0)?,
                    bm25_rank: r.get(1)?,
                    file_name: r.get(2)?,
                })
            })
            .map_db()?
            .collect::<Result<Vec<_>, _>>()
            .map_db()?;
        Ok(rows)
    }

    /// Searches spoken ASR segments via `transcript_fts`.
    pub fn search_transcript_fts(
        conn: &Connection,
        raw_query: &str,
        limit: usize,
    ) -> Result<Vec<TranscriptFtsHit>, UvError> {
        let Some(fts_query) = sanitize_fts5_query(raw_query) else {
            return Ok(Vec::new());
        };
        let mut stmt = conn
            .prepare(
                "
                SELECT ts.id, ts.asset_id, ts.scene_id, ts.start_ms, ts.end_ms, ts.text, bm25(transcript_fts) AS rank
                FROM transcript_fts tf
                JOIN transcript_segments ts ON ts.id = tf.rowid
                WHERE transcript_fts MATCH ?1
                ORDER BY rank ASC
                LIMIT ?2
                ",
            )
            .map_db()?;

        let rows = stmt
            .query_map(params![fts_query, limit as i64], |r| {
                Ok(TranscriptFtsHit {
                    segment_id: r.get(0)?,
                    asset_id: r.get(1)?,
                    scene_id: r.get(2)?,
                    start_ms: r.get(3)?,
                    end_ms: r.get(4)?,
                    text: r.get(5)?,
                    bm25_rank: r.get(6)?,
                })
            })
            .map_db()?
            .collect::<Result<Vec<_>, _>>()
            .map_db()?;
        Ok(rows)
    }

    /// Searches recognized frame text via `ocr_fts`.
    pub fn search_ocr_fts(
        conn: &Connection,
        raw_query: &str,
        limit: usize,
    ) -> Result<Vec<OcrFtsHit>, UvError> {
        let Some(fts_query) = sanitize_fts5_query(raw_query) else {
            return Ok(Vec::new());
        };
        let mut stmt = conn
            .prepare(
                "
                SELECT ob.id, ob.asset_id, ob.scene_id, ob.ts_ms, ob.text, bm25(ocr_fts) AS rank
                FROM ocr_fts ofts
                JOIN ocr_blocks ob ON ob.id = ofts.rowid
                WHERE ocr_fts MATCH ?1
                ORDER BY rank ASC
                LIMIT ?2
                ",
            )
            .map_db()?;

        let rows = stmt
            .query_map(params![fts_query, limit as i64], |r| {
                Ok(OcrFtsHit {
                    block_id: r.get(0)?,
                    asset_id: r.get(1)?,
                    scene_id: r.get(2)?,
                    ts_ms: r.get(3)?,
                    text: r.get(4)?,
                    bm25_rank: r.get(5)?,
                })
            })
            .map_db()?
            .collect::<Result<Vec<_>, _>>()
            .map_db()?;
        Ok(rows)
    }

    /// Inserts a vector into `vec_<space>`, `vec_map`, and optionally `vec_full_blobs` atomically.
    ///
    /// In autocommit mode, an immediate transaction covers generation resolution and the write, so
    /// a concurrent publish cannot retire the selected generation between those steps. Inside an
    /// existing transaction, both steps join that transaction; its caller then owns the write lock
    /// and generation lifecycle. When the database carries schema 9 (`vec_map.generation`), the row
    /// is tagged with the currently published generation. A pre-schema-9 database keeps the legacy
    /// `INSERT` without the column.
    pub fn insert_vector(conn: &Connection, entry: &NewVectorEntry) -> Result<i64, UvError> {
        if conn.is_autocommit() {
            let tx = Transaction::new_unchecked(conn, TransactionBehavior::Immediate).map_db()?;
            let generation = if IndexGenerationRepo::generation_schema_present(&tx)? {
                Some(IndexGenerationRepo::current_write_generation(&tx)?)
            } else {
                None
            };
            let vec_rowid = Self::insert_vector_in_generation(&tx, entry, generation)?;
            tx.commit().map_db()?;
            return Ok(vec_rowid);
        }

        let generation = if IndexGenerationRepo::generation_schema_present(conn)? {
            Some(IndexGenerationRepo::current_write_generation(conn)?)
        } else {
            None
        };
        Self::insert_vector_in_generation(conn, entry, generation)
    }

    /// Inserts a vector explicitly tagged with `generation` (`None` = legacy schema).
    ///
    /// Builder code passes the `building` generation it is filling. The caller owns generation
    /// resolution/lifecycle and must prevent a concurrent publish from retiring `generation` before
    /// this insert commits; regular callers should use [`SearchRepo::insert_vector`], which acquires
    /// the required immediate transaction. This method only protects its own writes with a savepoint.
    ///
    /// `created_at` is treated as a logical version and advanced past any previous vector or
    /// tombstone for the same identity. The adjusted value is persisted in `vec_map`.
    pub fn insert_vector_in_generation(
        conn: &Connection,
        entry: &NewVectorEntry,
        generation: Option<i64>,
    ) -> Result<i64, UvError> {
        with_savepoint(conn, "vec_insert", || {
            let created_at = monotonic_created_at(conn, entry)?;
            let table = vec_table_name(entry.space);
            let insert_sql = format!("INSERT INTO {table} (embedding) VALUES (?1)");
            conn.execute(&insert_sql, params![entry.embedding])
                .map_db()?;
            let vec_rowid = conn.last_insert_rowid();

            if let Some(generation) = generation {
                conn.execute(
                    "
                    INSERT INTO vec_map (
                      space, vec_rowid, ref_kind, ref_id, asset_id, scene_id, frame_id, ts_ms, model_id, dim, created_at, generation
                    ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)
                    ",
                    params![
                        entry.space.as_str(),
                        vec_rowid,
                        entry.ref_kind.as_str(),
                        entry.ref_id,
                        entry.asset_id,
                        entry.scene_id,
                        entry.frame_id,
                        entry.ts_ms,
                        entry.model_id,
                        entry.dim,
                        created_at,
                        generation,
                    ],
                )
                .map_db()?;
            } else {
                conn.execute(
                    "
                    INSERT INTO vec_map (
                      space, vec_rowid, ref_kind, ref_id, asset_id, scene_id, frame_id, ts_ms, model_id, dim, created_at
                    ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
                    ",
                    params![
                        entry.space.as_str(),
                        vec_rowid,
                        entry.ref_kind.as_str(),
                        entry.ref_id,
                        entry.asset_id,
                        entry.scene_id,
                        entry.frame_id,
                        entry.ts_ms,
                        entry.model_id,
                        entry.dim,
                        created_at,
                    ],
                )
                .map_db()?;
            }

            if let Some(full_f16) = &entry.full_blob_f16 {
                if entry.space == Space::Face {
                    return Err(UvError::InvalidInput(
                        "vec_full_blobs does not store face embeddings".to_owned(),
                    ));
                }
                conn.execute(
                    "
                    INSERT INTO vec_full_blobs (space, vec_rowid, asset_id, model_id, embedding_f16)
                    VALUES (?1, ?2, ?3, ?4, ?5)
                    ",
                    params![
                        entry.space.as_str(),
                        vec_rowid,
                        entry.asset_id,
                        entry.model_id,
                        full_f16,
                    ],
                )
                .map_db()?;
            }

            Ok(vec_rowid)
        })
    }

    /// Loads vectors for a single `(space, model_id)` pair (never mixing models).
    ///
    /// Only the published index generation is returned; retired/building generations stay out of
    /// catalog export and duplicate detection. A pre-schema-9 database returns every row.
    pub fn load_vectors(
        conn: &Connection,
        space: Space,
        model_id: &str,
    ) -> Result<Vec<StoredVectorRow>, UvError> {
        let table = vec_table_name(space);
        let generation = IndexGenerationRepo::published_generation_if_supported(conn)?;
        let mut args: Vec<Value> = vec![
            Value::Text(space.as_str().to_owned()),
            Value::Text(model_id.to_owned()),
        ];
        let mut sql = format!(
            "
            SELECT m.vec_rowid, m.asset_id, m.scene_id, m.frame_id, m.ts_ms, m.ref_kind, m.ref_id, m.model_id, m.dim, v.embedding
            FROM vec_map m
            JOIN {table} v ON v.rowid = m.vec_rowid
            WHERE m.space = ?1 AND m.model_id = ?2
            "
        );
        if let Some(generation) = generation {
            args.push(Value::Integer(generation));
            sql.push_str(&format!(" AND m.generation = ?{}", args.len()));
        }
        if SpaceJournalRepo::journal_schema_present(conn)? {
            sql.push_str(
                " AND NOT EXISTS (
                     SELECT 1 FROM space_journal j
                     WHERE j.operation = 'delete'
                       AND j.space = m.space AND j.model_id = m.model_id
                       AND j.asset_id = m.asset_id AND j.ref_kind = m.ref_kind
                       AND j.ref_id IS m.ref_id AND j.scene_id IS m.scene_id
                       AND j.frame_id IS m.frame_id AND j.ts_ms IS m.ts_ms
                       AND j.deleted_at_ms >= m.created_at
                   )",
            );
        }
        let mut stmt = conn.prepare(&sql).map_db()?;
        let rows = stmt
            .query_map(rusqlite::params_from_iter(args), |r| {
                let rk_s: String = r.get(5)?;
                Ok(StoredVectorRow {
                    vec_rowid: r.get(0)?,
                    asset_id: r.get(1)?,
                    scene_id: r.get(2)?,
                    frame_id: r.get(3)?,
                    ts_ms: r.get(4)?,
                    ref_kind: parse_ref_kind(&rk_s),
                    ref_id: r.get(6)?,
                    model_id: r.get(7)?,
                    dim: r.get(8)?,
                    embedding: r.get(9)?,
                })
            })
            .map_db()?
            .collect::<Result<Vec<_>, _>>()
            .map_db()?;
        Ok(rows)
    }

    /// Counts distinct assets with at least one live vector for one `(space, model_id)` pair.
    ///
    /// Only the published generation is visible; pre-schema-9 databases treat every row as the
    /// implicit legacy generation. Tombstones use the same version-aware predicate as
    /// [`SearchRepo::load_vectors`].
    pub fn count_live_vectors(
        conn: &Connection,
        space: Space,
        model_id: &str,
    ) -> Result<usize, UvError> {
        let generation = IndexGenerationRepo::published_generation_if_supported(conn)?;
        let mut args: Vec<Value> = vec![
            Value::Text(space.as_str().to_owned()),
            Value::Text(model_id.to_owned()),
        ];
        let mut sql = "SELECT COUNT(DISTINCT m.asset_id)
             FROM vec_map m
             WHERE m.space = ?1 AND m.model_id = ?2"
            .to_owned();
        if let Some(generation) = generation {
            args.push(Value::Integer(generation));
            sql.push_str(&format!(" AND m.generation = ?{}", args.len()));
        }
        if SpaceJournalRepo::journal_schema_present(conn)? {
            sql.push_str(
                " AND NOT EXISTS (
                     SELECT 1 FROM space_journal j
                     WHERE j.operation = 'delete'
                       AND j.space = m.space AND j.model_id = m.model_id
                       AND j.asset_id = m.asset_id AND j.ref_kind = m.ref_kind
                       AND j.ref_id IS m.ref_id AND j.scene_id IS m.scene_id
                       AND j.frame_id IS m.frame_id AND j.ts_ms IS m.ts_ms
                       AND j.deleted_at_ms >= m.created_at
                   )",
            );
        }
        let count: i64 = conn
            .query_row(&sql, rusqlite::params_from_iter(args), |row| row.get(0))
            .map_db()?;
        usize::try_from(count).map_err(|_| {
            UvError::Database("live vector asset count exceeds the supported range".to_owned())
        })
    }

    /// Point-lookup of the full 768d `fp16` blob for exact Matryoshka top-K re-ranking.
    pub fn get_full_blob(
        conn: &Connection,
        space: Space,
        vec_rowid: i64,
    ) -> Result<Option<Vec<u8>>, UvError> {
        conn.query_row(
            "SELECT embedding_f16 FROM vec_full_blobs WHERE space = ?1 AND vec_rowid = ?2",
            params![space.as_str(), vec_rowid],
            |r| r.get(0),
        )
        .optional()
        .map_db()
    }

    /// Deletes every vector of one space that belongs to `asset_id` (catalog re-sync).
    ///
    /// In autocommit mode, an immediate transaction covers scope selection, journaling, and
    /// deletion. Inside an existing transaction, the work joins it directly. Each tombstone is
    /// stamped at or after that row's logical creation version, even when it is ahead of the wall
    /// clock.
    pub fn delete_vectors_for_asset(
        conn: &Connection,
        asset_id: AssetId,
        space: Space,
    ) -> Result<usize, UvError> {
        if conn.is_autocommit() {
            let tx = Transaction::new_unchecked(conn, TransactionBehavior::Immediate).map_db()?;
            let removed = delete_vectors_with_logical_time(
                &tx,
                "m.space = ?1 AND m.asset_id = ?2",
                vec![
                    Value::Text(space.as_str().to_owned()),
                    Value::Integer(asset_id),
                ],
                "f.space = ?1 AND f.asset_id = ?2",
            )?;
            tx.commit().map_db()?;
            return Ok(removed);
        }
        delete_vectors_with_logical_time(
            conn,
            "m.space = ?1 AND m.asset_id = ?2",
            vec![
                Value::Text(space.as_str().to_owned()),
                Value::Integer(asset_id),
            ],
            "f.space = ?1 AND f.asset_id = ?2",
        )
    }

    /// Deletes every vector in one `(space, model_id)` scope with per-row logical timestamps.
    ///
    /// Only autocommit callers acquire a new immediate transaction; callers inside an existing
    /// transaction join it directly and retain ownership of its lock and commit/rollback.
    pub fn delete_vectors_for_space(
        conn: &Connection,
        space: Space,
        model_id: &str,
    ) -> Result<usize, UvError> {
        if conn.is_autocommit() {
            let tx = Transaction::new_unchecked(conn, TransactionBehavior::Immediate).map_db()?;
            let removed = delete_vectors_with_logical_time(
                &tx,
                "m.space = ?1 AND m.model_id = ?2",
                vec![
                    Value::Text(space.as_str().to_owned()),
                    Value::Text(model_id.to_owned()),
                ],
                "f.space = ?1 AND f.model_id = ?2",
            )?;
            tx.commit().map_db()?;
            return Ok(removed);
        }
        delete_vectors_with_logical_time(
            conn,
            "m.space = ?1 AND m.model_id = ?2",
            vec![
                Value::Text(space.as_str().to_owned()),
                Value::Text(model_id.to_owned()),
            ],
            "f.space = ?1 AND f.model_id = ?2",
        )
    }

    /// Grava um evento e todas as suas impressões atomicamente, retornando o `search_event_id`.
    ///
    /// As impressões devem usar `event_id: 0` como marcador de ausência; o ID gerado para o evento
    /// é associado automaticamente. Os rankings devem ser não negativos e estritamente crescentes
    /// na ordem do lote. Consulta vazia e lote sem impressões são rejeitados.
    ///
    /// Em autocommit, uma transação imediata cobre todas as inserções. Dentro de uma transação
    /// externa, a operação entra em um savepoint e o chamador continua responsável pelo commit.
    pub fn log_search_event_with_impressions(
        conn: &Connection,
        evt: &NewSearchEvent,
        impressions: &[NewSearchImpression],
    ) -> Result<i64, UvError> {
        if evt.query.trim().is_empty() {
            return Err(UvError::InvalidInput(
                "a consulta do evento de busca não pode ser vazia".to_owned(),
            ));
        }
        if impressions.is_empty() {
            return Err(UvError::InvalidInput(
                "o lote de impressões não pode ser vazio".to_owned(),
            ));
        }
        for (index, imp) in impressions.iter().enumerate() {
            if imp.event_id != 0 {
                return Err(UvError::InvalidInput(format!(
                    "a impressão {index} já possui event_id {}; use 0 para ausência",
                    imp.event_id
                )));
            }
            if imp.rank < 0 {
                return Err(UvError::InvalidInput(format!(
                    "o ranking da impressão {index} não pode ser negativo"
                )));
            }
        }
        for pair in impressions.windows(2) {
            if pair[0].rank >= pair[1].rank {
                return Err(UvError::InvalidInput(format!(
                    "os rankings das impressões devem ser estritamente crescentes: {} seguido de {}",
                    pair[0].rank, pair[1].rank
                )));
            }
        }

        let write_batch = || {
            let event_id = Self::insert_search_event(conn, evt)?;
            let mut stmt = conn.prepare(INSERT_SEARCH_IMPRESSION_SQL).map_db()?;
            for imp in impressions {
                Self::execute_search_impression(&mut stmt, imp, event_id)?;
            }
            Ok(event_id)
        };

        if conn.is_autocommit() {
            let tx = Transaction::new_unchecked(conn, TransactionBehavior::Immediate).map_db()?;
            let event_id = write_batch()?;
            tx.commit().map_db()?;
            Ok(event_id)
        } else {
            with_savepoint(conn, "search_event_with_impressions", write_batch)
        }
    }

    pub fn log_search_event(conn: &Connection, evt: &NewSearchEvent) -> Result<i64, UvError> {
        Self::insert_search_event(conn, evt)
    }

    /// Grava várias impressões de um evento já existente numa única transação.
    ///
    /// Mantém o worker de telemetria fora de N commits: o evento pode ser criado
    /// sincronicamente (para devolver o id à busca) e as impressões chegam depois em lote.
    pub fn log_impressions_for_event(
        conn: &Connection,
        event_id: i64,
        impressions: &[NewSearchImpression],
    ) -> Result<usize, UvError> {
        if event_id <= 0 {
            return Err(UvError::InvalidInput(format!(
                "event_id deve ser positivo, recebido {event_id}"
            )));
        }
        if impressions.is_empty() {
            return Err(UvError::InvalidInput(
                "o lote de impressões não pode ser vazio".to_owned(),
            ));
        }
        for (index, imp) in impressions.iter().enumerate() {
            if imp.event_id != 0 && imp.event_id != event_id {
                return Err(UvError::InvalidInput(format!(
                    "a impressão {index} aponta para o evento {}, esperado {event_id}",
                    imp.event_id
                )));
            }
            if imp.rank < 0 {
                return Err(UvError::InvalidInput(format!(
                    "o ranking da impressão {index} não pode ser negativo"
                )));
            }
        }
        for pair in impressions.windows(2) {
            if pair[0].rank >= pair[1].rank {
                return Err(UvError::InvalidInput(format!(
                    "os rankings das impressões devem ser estritamente crescentes: {} seguido de {}",
                    pair[0].rank, pair[1].rank
                )));
            }
        }

        let write_batch = || {
            let mut stmt = conn.prepare(INSERT_SEARCH_IMPRESSION_SQL).map_db()?;
            for imp in impressions {
                Self::execute_search_impression(&mut stmt, imp, event_id)?;
            }
            Ok(impressions.len())
        };

        if conn.is_autocommit() {
            let tx = Transaction::new_unchecked(conn, TransactionBehavior::Immediate).map_db()?;
            let written = write_batch()?;
            tx.commit().map_db()?;
            Ok(written)
        } else {
            with_savepoint(conn, "search_impressions_batch", write_batch)
        }
    }

    fn insert_search_event(conn: &Connection, evt: &NewSearchEvent) -> Result<i64, UvError> {
        let mode_s = match evt.mode {
            SearchMode::Fast => "fast",
            SearchMode::Deep => "deep",
        };
        conn.execute(
            "
            INSERT INTO search_events (query, filters_json, mode, planner, result_count, latency_ms, created_at)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
            ",
            params![
                evt.query,
                evt.filters_json,
                mode_s,
                evt.planner,
                evt.result_count,
                evt.latency_ms,
                evt.created_at,
            ],
        )
        .map_db()?;
        Ok(conn.last_insert_rowid())
    }

    pub fn log_impression(conn: &Connection, imp: &NewSearchImpression) -> Result<i64, UvError> {
        let mut stmt = conn.prepare(INSERT_SEARCH_IMPRESSION_SQL).map_db()?;
        Self::execute_search_impression(&mut stmt, imp, imp.event_id)?;
        Ok(conn.last_insert_rowid())
    }

    fn execute_search_impression(
        stmt: &mut rusqlite::Statement<'_>,
        imp: &NewSearchImpression,
        event_id: i64,
    ) -> Result<(), UvError> {
        stmt.execute(params![
            event_id,
            imp.asset_id,
            imp.ts_ms,
            imp.rank,
            imp.score,
            imp.channel,
            i64::from(imp.clicked),
            imp.dwell_ms,
            imp.feedback,
        ])
        .map_db()?;
        Ok(())
    }

    pub fn get_setting(conn: &Connection, key: &str) -> Result<Option<String>, UvError> {
        conn.query_row(
            "SELECT value FROM settings WHERE key = ?1",
            params![key],
            |r| r.get(0),
        )
        .optional()
        .map_db()
    }

    pub fn set_setting(conn: &Connection, key: &str, value: &str) -> Result<(), UvError> {
        conn.execute(
            "
            INSERT INTO settings (key, value) VALUES (?1, ?2)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            ",
            params![key, value],
        )
        .map_db()?;
        Ok(())
    }
}

/// Atomically journals and removes a vector scope, advancing each deletion timestamp past that
/// row's logical creation version when the wall clock is behind it.
fn delete_vectors_with_logical_time(
    conn: &Connection,
    map_clause: &str,
    args: Vec<Value>,
    blob_clause: &str,
) -> Result<usize, UvError> {
    with_savepoint(conn, "vec_delete_logical", || {
        if !SpaceJournalRepo::journal_schema_present(conn)? {
            return Err(UvError::Database(
                "space_journal is not available in this database (migration 0010 is missing)"
                    .to_owned(),
            ));
        }
        let now = now_unix_ms();
        let select_sql = format!(
            "SELECT m.space, m.model_id, m.asset_id, m.ref_kind, m.ref_id, m.scene_id,
                    m.frame_id, m.ts_ms, m.created_at, m.vec_rowid
             FROM vec_map m WHERE {map_clause} ORDER BY m.space, m.vec_rowid"
        );
        let rows: Vec<(VectorTombstone, i64)> = {
            let mut stmt = conn.prepare(&select_sql).map_db()?;
            stmt.query_map(rusqlite::params_from_iter(args.iter().cloned()), |row| {
                let space_s: String = row.get(0)?;
                let ref_kind_s: String = row.get(3)?;
                let created_at: i64 = row.get(8)?;
                Ok((
                    VectorTombstone {
                        operation: SpaceJournalOperation::Delete,
                        space: parse_space(&space_s),
                        model_id: row.get(1)?,
                        asset_id: row.get(2)?,
                        ref_kind: parse_ref_kind(&ref_kind_s),
                        ref_id: row.get(4)?,
                        scene_id: row.get(5)?,
                        frame_id: row.get(6)?,
                        ts_ms: row.get(7)?,
                        vector_created_at_ms: created_at,
                        deleted_at_ms: now.max(created_at),
                    },
                    row.get(9)?,
                ))
            })
            .map_db()?
            .collect::<Result<Vec<_>, _>>()
            .map_db()?
        };

        for (tombstone, _) in &rows {
            SpaceJournalRepo::record_delete(conn, tombstone)?;
        }
        for (tombstone, vec_rowid) in &rows {
            let table = vec_table_name(tombstone.space);
            conn.execute(
                &format!("DELETE FROM {table} WHERE rowid = ?1"),
                params![vec_rowid],
            )
            .map_db()?;
            conn.execute(
                "DELETE FROM vec_full_blobs WHERE space = ?1 AND vec_rowid = ?2",
                params![tombstone.space.as_str(), vec_rowid],
            )
            .map_db()?;
            conn.execute(
                "DELETE FROM vec_map WHERE space = ?1 AND vec_rowid = ?2",
                params![tombstone.space.as_str(), vec_rowid],
            )
            .map_db()?;
        }
        conn.execute(
            &format!("DELETE FROM vec_full_blobs AS f WHERE {blob_clause}"),
            rusqlite::params_from_iter(args),
        )
        .map_db()?;
        Ok(rows.len())
    })
}

/// Advances a caller-supplied timestamp into a strictly newer logical version for one identity.
fn monotonic_created_at(conn: &Connection, entry: &NewVectorEntry) -> Result<i64, UvError> {
    let mut created_at = entry.created_at;
    let previous_created_at: Option<i64> = conn
        .query_row(
            "SELECT MAX(m.created_at)
             FROM vec_map m
             WHERE m.space = ?1 AND m.model_id = ?2 AND m.asset_id = ?3
               AND m.ref_kind = ?4 AND m.ref_id IS ?5 AND m.scene_id IS ?6
               AND m.frame_id IS ?7 AND m.ts_ms IS ?8",
            params![
                entry.space.as_str(),
                entry.model_id,
                entry.asset_id,
                entry.ref_kind.as_str(),
                entry.ref_id,
                entry.scene_id,
                entry.frame_id,
                entry.ts_ms,
            ],
            |row| row.get(0),
        )
        .map_db()?;
    if let Some(previous) = previous_created_at
        && previous >= created_at
    {
        created_at = previous.checked_add(1).ok_or_else(|| {
            UvError::InvalidInput(
                "vector logical version exhausted the i64 timestamp range".to_owned(),
            )
        })?;
    }
    if SpaceJournalRepo::journal_schema_present(conn)? {
        let deleted_at: Option<i64> = conn
            .query_row(
                "SELECT MAX(j.deleted_at_ms)
                 FROM space_journal j
                 WHERE j.operation = 'delete'
                   AND j.space = ?1 AND j.model_id = ?2 AND j.asset_id = ?3
                   AND j.ref_kind = ?4 AND j.ref_id IS ?5 AND j.scene_id IS ?6
                   AND j.frame_id IS ?7 AND j.ts_ms IS ?8",
                params![
                    entry.space.as_str(),
                    entry.model_id,
                    entry.asset_id,
                    entry.ref_kind.as_str(),
                    entry.ref_id,
                    entry.scene_id,
                    entry.frame_id,
                    entry.ts_ms,
                ],
                |row| row.get(0),
            )
            .map_db()?;
        if let Some(deleted) = deleted_at
            && deleted >= created_at
        {
            created_at = deleted.checked_add(1).ok_or_else(|| {
                UvError::InvalidInput(
                    "vector logical version exhausted the i64 timestamp range".to_owned(),
                )
            })?;
        }
    }
    Ok(created_at)
}

/// Sanitizes arbitrary user input (including PT-BR accents, hyphens, parentheses) into safe FTS5 tokens.
pub fn sanitize_fts5_query(raw: &str) -> Option<String> {
    let tokens: Vec<String> = raw
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|tok| !tok.is_empty())
        .map(|tok| format!("\"{tok}\"*"))
        .collect();

    if tokens.is_empty() {
        None
    } else {
        Some(tokens.join(" "))
    }
}

fn parse_space(value: &str) -> Space {
    match value {
        "audio" => Space::Audio,
        "text" => Space::Text,
        "face" => Space::Face,
        _ => Space::Visual,
    }
}

fn parse_ref_kind(s: &str) -> RefKind {
    match s {
        "scene" => RefKind::Scene,
        "audio_window" => RefKind::AudioWindow,
        "transcript_segment" => RefKind::TranscriptSegment,
        "ocr_block" => RefKind::OcrBlock,
        "face" => RefKind::Face,
        _ => RefKind::Photo,
    }
}
