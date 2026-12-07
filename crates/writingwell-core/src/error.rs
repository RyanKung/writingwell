//! Algebraic error types for `writingwell-core`.

use thiserror::Error;

/// Recoverable domain errors produced by the WritingWell engine.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum WritingWellError {
    /// Output format string was not `"sexp"` or `"json"`.
    #[error("unsupported output format: {0}")]
    UnsupportedFormat(String),

    /// Prolog parser encountered invalid syntax.
    #[error("prolog parse error at token {position}: {message}")]
    PrologParse {
        /// Zero-based token index where parsing failed.
        position: usize,
        /// Human-readable parse diagnostic.
        message: String,
    },

    /// Prolog evaluation exceeded its deterministic step budget.
    #[error("prolog inference step budget exceeded ({limit} steps)")]
    PrologStepLimit {
        /// Configured maximum resolution steps.
        limit: usize,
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
