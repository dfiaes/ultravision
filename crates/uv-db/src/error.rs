use rusqlite::Connection;
use std::time::{SystemTime, UNIX_EPOCH};
use uv_core::UvError;

/// Converts a `rusqlite::Error` into `UvError::Database` without leaking `rusqlite` outside `uv-db`.
pub fn db_err(err: rusqlite::Error) -> UvError {
    UvError::Database(err.to_string())
}

/// Extension trait for mapping `Result<T, rusqlite::Error>` to `Result<T, UvError>`.
pub trait SqliteResultExt<T> {
    fn map_db(self) -> Result<T, UvError>;
}

impl<T> SqliteResultExt<T> for Result<T, rusqlite::Error> {
    fn map_db(self) -> Result<T, UvError> {
        self.map_err(db_err)
    }
}

/// Helper for converting `QueryReturnedNoRows` into `Ok(None)`.
pub trait OptionalExt<T> {
    fn optional(self) -> Result<Option<T>, rusqlite::Error>;
}

impl<T> OptionalExt<T> for Result<T, rusqlite::Error> {
    fn optional(self) -> Result<Option<T>, rusqlite::Error> {
        match self {
            Ok(v) => Ok(Some(v)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e),
        }
    }
}

/// Executes `op` inside a SQLite `SAVEPOINT`, safe both standalone and inside an outer transaction.
pub fn with_savepoint<T>(
    conn: &Connection,
    name: &str,
    op: impl FnOnce() -> Result<T, UvError>,
) -> Result<T, UvError> {
    conn.execute_batch(&format!("SAVEPOINT {name};")).map_db()?;
    match op() {
        Ok(val) => {
            conn.execute_batch(&format!("RELEASE SAVEPOINT {name};"))
                .map_db()?;
            Ok(val)
        }
        Err(err) => {
            let _ = conn.execute_batch(&format!(
                "ROLLBACK TO SAVEPOINT {name}; RELEASE SAVEPOINT {name};"
            ));
            Err(err)
        }
    }
}

/// Current UTC epoch time in milliseconds.
pub fn now_unix_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}
