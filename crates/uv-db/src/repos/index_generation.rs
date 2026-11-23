//! Index generation registry and atomic publish/swap (UV2-104, schema 9).
//!
//! A library owns a small registry of index generations. Exactly one of them is
//! `published`: search (see `uv_index::SqliteVecIndex`) only reads `vec_map` rows
//! tagged with [`IndexGenerationRepo::published_generation`]. A reindex writes a
//! `building` generation, whose rows are invisible to search, and [`publish`]
//! flips the pointer in one SQLite transaction, retiring the previous one.
//!
//! A crash before `publish` therefore leaves the previous generation published
//! and searchable; the half-built generation stays `building` until the next
//! build retires it or it is purged.
//!
//! Older databases (before migration `0009`) have no `index_state` table nor a
//! `vec_map.generation` column; [`generation_schema_present`] returns `false`
//! and callers keep the legacy behaviour (every row is implicitly generation 1,
//! with no filter).
//!
//! [`publish`]: IndexGenerationRepo::publish

use crate::error::{SqliteResultExt, now_unix_ms, with_savepoint};
use rusqlite::{Connection, OptionalExtension, params};
use uv_core::UvError;

/// Generation id that owns every row of a library migrated from schema 8 or earlier.
pub const LEGACY_GENERATION_ID: i64 = 1;

/// Lifecycle of one index generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GenerationState {
    /// Being filled by a reindex; never read by search.
    Building,
    /// The generation search reads.
    Published,
    /// Superseded by a publish; kept for rollback/inspection until purged.
    Retired,
}

impl GenerationState {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Building => "building",
            Self::Published => "published",
            Self::Retired => "retired",
        }
    }

    fn parse(value: &str) -> Option<Self> {
        match value {
            "building" => Some(Self::Building),
            "published" => Some(Self::Published),
            "retired" => Some(Self::Retired),
            _ => None,
        }
    }
}

/// One row of `index_generations`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndexGeneration {
    pub id: i64,
    pub created_at_ms: i64,
    pub state: GenerationState,
    pub base_generation: Option<i64>,
    pub asset_count: i64,
    pub vector_count: i64,
    pub manifest_sha256: Option<String>,
}

/// Read/write access to `index_generations` and the `index_state` pointer.
pub struct IndexGenerationRepo;

impl IndexGenerationRepo {
    /// True when the database carries the schema-9 generation tables *and* the
    /// `vec_map.generation` column. Pre-9 databases answer `false` and keep the
    /// unfiltered legacy search path.
    pub fn generation_schema_present(conn: &Connection) -> Result<bool, UvError> {
        let has_state = conn
            .query_row(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'index_state'",
                [],
                |row| row.get::<_, i64>(0),
            )
            .optional()
            .map_db()?
            .is_some();
        if !has_state {
            return Ok(false);
        }
        table_has_column(conn, "vec_map", "generation")
    }

    /// The generation search must read.
    ///
    /// Returns `Ok(None)` for a pre-9 database (legacy: all rows are generation 1).
    /// A schema-9 database whose pointer is absent, `NULL`, points at a generation that
    /// is not `published`, or points at a missing registry row (a swap that did not
    /// complete) is an explicit error: search must fail instead of serving
    /// half-indexed data.
    pub fn published_generation_if_supported(conn: &Connection) -> Result<Option<i64>, UvError> {
        if !Self::generation_schema_present(conn)? {
            return Ok(None);
        }
        let pointer: Option<(Option<i64>, Option<String>)> = conn
            .query_row(
                "SELECT s.published_generation, g.state
                 FROM index_state s
                 LEFT JOIN index_generations g ON g.id = s.published_generation
                 WHERE s.id = 1",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()
            .map_db()?;
        match pointer {
            Some((Some(generation), Some(state)))
                if state == GenerationState::Published.as_str() =>
            {
                Ok(Some(generation))
            }
            Some((Some(generation), Some(state))) => Err(UvError::Database(format!(
                "index generation {generation} is {state}, not published; search is blocked until \
                 the swap completes"
            ))),
            Some((Some(generation), None)) => Err(UvError::Database(format!(
                "published index generation {generation} is missing from the registry; search is \
                 blocked until the index state is repaired"
            ))),
            Some((None, _)) => Err(UvError::Database(
                "no published index generation: index_state.published_generation is NULL; \
                 search is blocked until a generation is published"
                    .to_owned(),
            )),
            None => Err(UvError::Database(
                "index_state singleton row is missing; search is blocked while the index \
                 generation pointer is unavailable"
                    .to_owned(),
            )),
        }
    }

    /// Strict variant of [`published_generation_if_supported`]: requires schema 9.
    pub fn published_generation(conn: &Connection) -> Result<i64, UvError> {
        Self::published_generation_if_supported(conn)?.ok_or_else(|| {
            UvError::Database(
                "index generations are not available in this database (migration 0009 is missing)"
                    .to_owned(),
            )
        })
    }

    /// Generation new delta writes (incremental ingest) belong to: the published
    /// one, or generation 1 on a pre-9 database.
    pub fn current_write_generation(conn: &Connection) -> Result<i64, UvError> {
        Ok(Self::published_generation_if_supported(conn)?.unwrap_or(LEGACY_GENERATION_ID))
    }

    /// Loads one generation, or `None` when the id does not exist.
    pub fn get(conn: &Connection, generation: i64) -> Result<Option<IndexGeneration>, UvError> {
        conn.query_row(
            "SELECT id, created_at_ms, state, base_generation, asset_count, vector_count, manifest_sha256
             FROM index_generations WHERE id = ?1",
            params![generation],
            row_to_generation,
        )
        .optional()
        .map_db()
    }

    /// Every generation ordered by id (oldest first).
    pub fn list(conn: &Connection) -> Result<Vec<IndexGeneration>, UvError> {
        let mut stmt = conn
            .prepare(
                "SELECT id, created_at_ms, state, base_generation, asset_count, vector_count, manifest_sha256
                 FROM index_generations ORDER BY id ASC",
            )
            .map_db()?;
        let rows = stmt
            .query_map([], row_to_generation)
            .map_db()?
            .collect::<Result<Vec<_>, _>>()
            .map_db()?;
        Ok(rows)
    }

    /// Starts a `building` generation based on the currently published one.
    ///
    /// Any dangling `building` generation left by an interrupted run is retired
    /// first, so there is at most one active build. The new id is stored in
    /// `index_state.building_generation`; search keeps reading the published
    /// generation until [`IndexGenerationRepo::publish`] runs.
    pub fn start_build(conn: &Connection, manifest_sha256: Option<&str>) -> Result<i64, UvError> {
        with_savepoint(conn, "index_start_build", || {
            let now = now_unix_ms();
            let state_exists = conn
                .query_row("SELECT 1 FROM index_state WHERE id = 1", [], |row| {
                    row.get::<_, i64>(0)
                })
                .optional()
                .map_db()?
                .is_some();
            if !state_exists {
                return Err(UvError::Database(
                    "index_state singleton row is missing; cannot start an index generation build"
                        .to_owned(),
                ));
            }
            let base_generation: Option<i64> = conn
                .query_row(
                    "SELECT published_generation FROM index_state WHERE id = 1",
                    [],
                    |row| row.get(0),
                )
                .map_db()?;

            conn.execute(
                "UPDATE index_generations SET state = 'retired', retired_at_ms = ?1
                 WHERE state = 'building'",
                params![now],
            )
            .map_db()?;

            conn.execute(
                "INSERT INTO index_generations
                   (created_at_ms, state, base_generation, asset_count, vector_count, manifest_sha256)
                 VALUES (?1, 'building', ?2, 0, 0, ?3)",
                params![now, base_generation, manifest_sha256],
            )
            .map_db()?;
            let generation = conn.last_insert_rowid();

            conn.execute(
                "UPDATE index_state
                 SET building_generation = ?1, updated_at_ms = ?2
                 WHERE id = 1",
                params![generation, now],
            )
            .map_db()?;
            Ok(generation)
        })
    }

    /// Fails unless `generation` exists and is still `building`. Used before any
    /// builder write so a retired/published generation can never be mutated.
    pub fn ensure_building(conn: &Connection, generation: i64) -> Result<(), UvError> {
        match Self::get(conn, generation)? {
            Some(row) if row.state == GenerationState::Building => Ok(()),
            Some(row) => Err(UvError::Database(format!(
                "index generation {generation} is {} (expected building)",
                row.state.as_str()
            ))),
            None => Err(UvError::Database(format!(
                "index generation {generation} does not exist"
            ))),
        }
    }

    /// Records the builder's progress counters (invisible to search).
    pub fn record_counts(
        conn: &Connection,
        generation: i64,
        asset_count: i64,
        vector_count: i64,
    ) -> Result<(), UvError> {
        if asset_count < 0 || vector_count < 0 {
            return Err(UvError::InvalidInput(
                "index generation counts must not be negative".to_owned(),
            ));
        }
        let changed = conn
            .execute(
                "UPDATE index_generations SET asset_count = ?2, vector_count = ?3
                 WHERE id = ?1 AND state = 'building'",
                params![generation, asset_count, vector_count],
            )
            .map_db()?;
        if changed == 0 {
            return Err(UvError::Database(format!(
                "index generation {generation} is not building"
            )));
        }
        Ok(())
    }

    /// Publishes `generation` in **one** SQLite transaction: retires the previous
    /// published generation, recomputes its vector count, and flips
    /// `index_state.published_generation`.
    ///
    /// Any failure rolls the whole swap back, leaving the previous generation
    /// published. Search never observes an intermediate state because the pointer
    /// only changes when this transaction commits.
    pub fn publish(conn: &Connection, generation: i64) -> Result<(), UvError> {
        with_savepoint(conn, "index_publish", || {
            Self::ensure_building(conn, generation)?;
            let now = now_unix_ms();

            let vector_count: i64 = conn
                .query_row(
                    "SELECT COUNT(*) FROM vec_map WHERE generation = ?1",
                    params![generation],
                    |row| row.get(0),
                )
                .map_db()?;
            conn.execute(
                "UPDATE index_generations SET vector_count = ?2 WHERE id = ?1",
                params![generation, vector_count],
            )
            .map_db()?;

            conn.execute(
                "UPDATE index_generations
                 SET state = 'retired', retired_at_ms = ?1
                 WHERE state = 'published' AND id <> ?2",
                params![now, generation],
            )
            .map_db()?;
            conn.execute(
                "UPDATE index_generations
                 SET state = 'published', published_at_ms = ?2
                 WHERE id = ?1",
                params![generation, now],
            )
            .map_db()?;

            let changed = conn
                .execute(
                    "UPDATE index_state
                     SET published_generation = ?1, building_generation = NULL, updated_at_ms = ?2
                     WHERE id = 1",
                    params![generation, now],
                )
                .map_db()?;
            if changed == 0 {
                return Err(UvError::Database(
                    "index_state singleton row is missing; publish rolled back".to_owned(),
                ));
            }
            Ok(())
        })
    }

    /// Retires a build that was abandoned on purpose. The published generation is
    /// untouched.
    pub fn abandon(conn: &Connection, generation: i64) -> Result<(), UvError> {
        with_savepoint(conn, "index_abandon", || {
            let now = now_unix_ms();
            let changed = conn
                .execute(
                    "UPDATE index_generations SET state = 'retired', retired_at_ms = ?2
                     WHERE id = ?1 AND state = 'building'",
                    params![generation, now],
                )
                .map_db()?;
            if changed == 0 {
                return Err(UvError::Database(format!(
                    "index generation {generation} is not building"
                )));
            }
            conn.execute(
                "UPDATE index_state SET building_generation = NULL, updated_at_ms = ?2
                 WHERE id = 1 AND building_generation = ?1",
                params![generation, now],
            )
            .map_db()?;
            Ok(())
        })
    }

    /// Deletes the vector rows owned by a **retired** generation (space rows,
    /// `vec_full_blobs` and `vec_map`). The registry row is kept for audit.
    ///
    /// Publishing does not purge automatically: a retired generation stays on
    /// disk so a backup taken before the swap still contains it.
    pub fn purge(conn: &Connection, generation: i64) -> Result<u64, UvError> {
        with_savepoint(conn, "index_purge", || {
            let row = Self::get(conn, generation)?.ok_or_else(|| {
                UvError::Database(format!("index generation {generation} does not exist"))
            })?;
            if row.state != GenerationState::Retired {
                return Err(UvError::InvalidInput(format!(
                    "index generation {generation} is {}; only retired generations can be purged",
                    row.state.as_str()
                )));
            }

            for space in ["visual", "audio", "text", "face"] {
                let table = format!("vec_{space}");
                conn.execute(
                    &format!(
                        "DELETE FROM {table} WHERE rowid IN (
                           SELECT vec_rowid FROM vec_map WHERE generation = ?1 AND space = ?2
                         )"
                    ),
                    params![generation, space],
                )
                .map_db()?;
            }
            conn.execute(
                "DELETE FROM vec_full_blobs WHERE (space, vec_rowid) IN (
                   SELECT space, vec_rowid FROM vec_map WHERE generation = ?1
                 )",
                params![generation],
            )
            .map_db()?;
            let removed = conn
                .execute(
                    "DELETE FROM vec_map WHERE generation = ?1",
                    params![generation],
                )
                .map_db()?;
            Ok(removed as u64)
        })
    }
}

fn row_to_generation(row: &rusqlite::Row<'_>) -> rusqlite::Result<IndexGeneration> {
    let state: String = row.get(2)?;
    Ok(IndexGeneration {
        id: row.get(0)?,
        created_at_ms: row.get(1)?,
        state: GenerationState::parse(&state).unwrap_or(GenerationState::Retired),
        base_generation: row.get(3)?,
        asset_count: row.get(4)?,
        vector_count: row.get(5)?,
        manifest_sha256: row.get(6)?,
    })
}

fn table_has_column(conn: &Connection, table: &str, column: &str) -> Result<bool, UvError> {
    let mut stmt = conn
        .prepare(&format!("PRAGMA table_info({table})"))
        .map_db()?;
    let names = stmt
        .query_map([], |row| row.get::<_, String>(1))
        .map_db()?
        .collect::<Result<Vec<_>, _>>()
        .map_db()?;
    Ok(names.iter().any(|name| name == column))
}
