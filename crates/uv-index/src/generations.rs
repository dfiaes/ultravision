//! Published index generations and the atomic reindex swap (UV2-104).
//!
//! A reindex does not write over the live index. It opens a [`GenerationBuild`],
//! fills it with vectors, and calls [`GenerationBuild::publish`]; the publish runs
//! in one SQLite transaction that retires the previous generation and flips the
//! `index_state.published_generation` pointer. Until that commit, search keeps
//! reading the previous generation (see [`SqliteVecIndex::knn`]).
//!
//! An interrupted build (dropped handle, crash, `abandon` without publish) leaves
//! the previous generation published and the new rows invisible to search; the
//! dangling `building` row is retired by the next [`SqliteVecIndex::start_build`]
//! or via [`IndexGenerationRepo::purge`] after it is retired.

use rusqlite::{Connection, Transaction, TransactionBehavior};
use uv_core::{UvError, VectorItem};

use crate::vec_index::SqliteVecIndex;
use uv_db::{IndexGenerationRepo, SqliteResultExt};

impl SqliteVecIndex {
    /// Runs a generation registry mutation under `BEGIN IMMEDIATE`, so lifecycle validation and
    /// the write that depends on it cannot be separated by another connection.
    pub(crate) fn with_immediate_transaction<R>(
        &self,
        f: impl FnOnce(&Connection) -> Result<R, UvError>,
    ) -> Result<R, UvError> {
        self.with_conn(|conn| {
            let tx = Transaction::new_unchecked(conn, TransactionBehavior::Immediate).map_db()?;
            let result = f(&tx)?;
            tx.commit().map_db()?;
            Ok(result)
        })
    }

    /// Id of the generation search currently reads (schema 9 only).
    pub fn published_generation(&self) -> Result<i64, UvError> {
        self.with_conn(IndexGenerationRepo::published_generation)
    }

    /// Starts a `building` generation based on the currently published one and returns a handle
    /// that writes into it. Search is unaffected until [`GenerationBuild::publish`].
    pub fn start_build(
        &self,
        manifest_sha256: Option<&str>,
    ) -> Result<GenerationBuild<'_>, UvError> {
        let generation = self.with_immediate_transaction(|conn| {
            IndexGenerationRepo::start_build(conn, manifest_sha256)
        })?;
        Ok(GenerationBuild {
            index: self,
            generation,
        })
    }

    /// Publishes `generation` atomically (replaying the delta written during the build) and drops
    /// resident matrices so the next search loads the new generation.
    ///
    /// Does not verify a recorded manifest; use
    /// [`SqliteVecIndex::publish_generation_with_manifest`] when a hash must match. A generation
    /// that recorded a manifest fails here until the expected hash is supplied.
    pub fn publish_generation(&self, generation: i64) -> Result<(), UvError> {
        self.publish_generation_with_manifest(generation, None)
    }

    /// Publishes `generation` after verifying its recorded `manifest_sha256` against
    /// `expected_manifest_sha256` (see [`IndexGenerationRepo::publish_with_manifest`]).
    pub fn publish_generation_with_manifest(
        &self,
        generation: i64,
        expected_manifest_sha256: Option<&str>,
    ) -> Result<(), UvError> {
        self.with_immediate_transaction(|conn| {
            IndexGenerationRepo::publish_with_manifest(conn, generation, expected_manifest_sha256)
        })?;
        self.clear_matrix_cache()?;
        Ok(())
    }
}

/// Handle to one `building` generation.
///
/// Dropping the handle without publishing is the supported "interrupted reindex" outcome: the
/// published generation and search results are untouched. The handle is deliberately not
/// `Drop`-publishing anything.
pub struct GenerationBuild<'a> {
    index: &'a SqliteVecIndex,
    generation: i64,
}

impl GenerationBuild<'_> {
    /// Generation id being filled.
    pub fn generation(&self) -> i64 {
        self.generation
    }

    /// Inserts vectors into the building generation (same payload contract as
    /// [`SqliteVecIndex::upsert_with_full_blobs`]).
    pub fn upsert_with_full_blobs(
        &self,
        items: &[(&VectorItem, Option<&[f32]>)],
    ) -> Result<Vec<i64>, UvError> {
        self.index
            .upsert_with_full_blobs_in_generation(Some(self.generation), items)
    }

    /// Inserts vectors without full-precision blobs into the building generation.
    pub fn upsert(&self, items: &[VectorItem]) -> Result<(), UvError> {
        let paired: Vec<(&VectorItem, Option<&[f32]>)> =
            items.iter().map(|item| (item, None)).collect();
        self.index
            .upsert_with_full_blobs_in_generation(Some(self.generation), &paired)?;
        Ok(())
    }

    /// Records how many assets/vectors the builder intends the generation to hold. Invisible to
    /// search; [`IndexGenerationRepo::publish`] recomputes the vector count from `vec_map`.
    pub fn record_counts(&self, asset_count: i64, vector_count: i64) -> Result<(), UvError> {
        self.index.with_immediate_transaction(|conn| {
            IndexGenerationRepo::record_counts(conn, self.generation, asset_count, vector_count)
        })
    }

    /// Atomically replays the delta, retires the previous generation, publishes this one, and
    /// invalidates the resident matrices. Does not verify a recorded manifest; a build that
    /// recorded one fails here until [`GenerationBuild::publish_with_manifest`] supplies it.
    pub fn publish(self) -> Result<(), UvError> {
        self.index.publish_generation(self.generation)
    }

    /// Publishes this generation after verifying its recorded manifest hash.
    pub fn publish_with_manifest(
        self,
        expected_manifest_sha256: Option<&str>,
    ) -> Result<(), UvError> {
        self.index
            .publish_generation_with_manifest(self.generation, expected_manifest_sha256)
    }

    /// Retires the build on purpose without publishing. The previous generation stays published.
    pub fn abandon(self) -> Result<(), UvError> {
        self.index
            .with_immediate_transaction(|conn| IndexGenerationRepo::abandon(conn, self.generation))
    }
}
