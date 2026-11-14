use crate::ids::ModelId;

/// Unified domain error type for all UltraVision core and adapter crates.
///
/// Intentionally decoupled from `rusqlite`, `ort`, `gpui`, and `anyhow`.
#[derive(Debug, thiserror::Error)]
pub enum UvError {
    #[error("modelo indisponível: {0}")]
    ModelUnavailable(ModelId),

    #[error("codec não suportado: {0}")]
    UnsupportedCodec(String),

    #[error("arquivo ausente ou alterado: {0}")]
    StaleAsset(String),

    #[error("volume offline: {0}")]
    VolumeOffline(String),

    #[error("limite de VRAM excedido")]
    VramExhausted,

    #[error("cancelado")]
    Cancelled,

    #[error("entrada inválida: {0}")]
    InvalidInput(String),

    #[error("banco de dados: {0}")]
    Database(String),

    #[error("inferência: {0}")]
    Inference(String),

    #[error("mídia: {0}")]
    Media(String),

    #[error("plataforma: {0}")]
    Platform(String),

    #[error("não implementado: {0}")]
    NotImplemented(&'static str),

    #[error("io: {0}")]
    Io(#[from] std::io::Error),

    #[error("erro: {0}")]
    Other(String),
}
