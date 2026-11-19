use thiserror::Error;
use vortex_core::CoreError;

#[derive(Debug, Error, Clone, PartialEq)]
pub enum FoundryError {
    #[error("FWHT length {len} must be a non-zero power of two")]
    NonPowerOfTwoLength { len: usize },

    #[error("dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch { expected: usize, actual: usize },

    #[error("invalid STE alpha {0}; expected finite value in [0.0, 1.0]")]
    InvalidAlpha(f32),

    #[error("teacher tensor '{name}' not found in safetensors archive")]
    TensorNotFound { name: String },

    #[error("unsupported tensor dtype '{dtype}' for tensor '{name}' (expected F32, F16, or BF16)")]
    UnsupportedDtype { name: String, dtype: String },

    #[error("safetensors parse error: {0}")]
    Safetensors(String),

    #[error("fractal dictionary capacity exceeded ({count} unique seeds > u16::MAX)")]
    SeedDictionaryOverflow { count: usize },

    #[error("unknown fractal seed id {0}")]
    UnknownFractalSeed(u16),

    #[error("I/O error: {0}")]
    Io(String),

    #[error("core runtime error: {0}")]
    Core(String),
}

impl From<CoreError> for FoundryError {
    fn from(err: CoreError) -> Self {
        Self::Core(err.to_string())
    }
}

impl From<std::io::Error> for FoundryError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err.to_string())
    }
}
