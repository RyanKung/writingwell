//! Algebraic error types for `writingwell-core`.

use thiserror::Error;

/// Recoverable domain errors produced by the WritingWell engine.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum WritingWellError {
    /// Output format string was not `"sexp"` or `"json"`.
    #[error("unsupported output format: {0}")]
    UnsupportedFormat(String),

    /// Prolog parser or engine encountered invalid syntax or a query error.
    #[error("prolog error at token {position}: {message}")]
    PrologParse {
        /// Zero-based token index where parsing failed (or `0` for runtime errors).
        position: usize,
        /// Human-readable diagnostic.
        message: String,
    },

    /// JSON serialization failed.
    #[error("serialization error: {0}")]
    Serialization(String),

    /// Machine-learning model configuration or weight file was invalid.
    #[error("model load error: {0}")]
    ModelLoad(String),

    /// Bounded continual learning runtime rejected an event or invariant.
    #[error("continual learning error: {0}")]
    Continual(#[from] bclr::BclrError),
}
