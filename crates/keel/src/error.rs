use thiserror::Error;

/// Unified error type for all `keel` operations.
#[derive(Debug, Error)]
pub enum KeelError {
    #[error("empty input: {0}")]
    EmptyInput(&'static str),

    #[error("dimension mismatch in {context}: expected {expected}, got {actual}")]
    DimensionMismatch {
        expected: usize,
        actual: usize,
        context: &'static str,
    },

    #[error("insufficient data for {context}: need at least {required}, got {actual}")]
    InsufficientData {
        required: usize,
        actual: usize,
        context: &'static str,
    },

    #[error("invalid parameter: {0}")]
    InvalidParameter(String),

    #[error("numerical error: {0}")]
    NumericalError(String),

    #[error("optimization solver error: {0}")]
    SolverError(String),
}

pub type Result<T> = std::result::Result<T, KeelError>;
