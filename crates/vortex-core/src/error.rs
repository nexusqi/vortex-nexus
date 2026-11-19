use thiserror::Error;

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("invalid ternary value {0}; expected -1, 0, or +1")]
    InvalidTritValue(i8),

    #[error("trit index {0} out of bounds (must be < 64)")]
    IndexOutOfBounds(usize),

    #[error("slice length mismatch: weights={weights}, states={states}")]
    LengthMismatch { weights: usize, states: usize },

    #[error("hardware trap detected in TritPlane64 (lane mask: {lane_mask:#018x})")]
    HardwareTrapDetected { lane_mask: u64 },

    #[error("epoch arena out of memory: requested {requested} bytes, available {available} bytes")]
    ArenaOutOfMemory { requested: usize, available: usize },

    #[error("invalid arena offset {offset} for count {count} (capacity {capacity} bytes)")]
    InvalidArenaAccess {
        offset: u32,
        count: usize,
        capacity: usize,
    },

    #[error("hub handle {handle:#018x} not found in active epoch {epoch_id}")]
    HubNotFound { handle: u64, epoch_id: u16 },

    #[error("hub handle epoch {handle_epoch} does not match snapshot epoch {snapshot_epoch}")]
    EpochMismatch {
        handle_epoch: u16,
        snapshot_epoch: u16,
    },

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("lineage verification error: {0}")]
    Lineage(#[from] LineageError),
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum LineageError {
    #[error("unknown epoch id {0}")]
    UnknownEpoch(u16),

    #[error("duplicate epoch id {0} in lineage DAG")]
    DuplicateEpoch(u16),

    #[error("epoch {0} genesis root hash mismatch")]
    GenesisMismatch(u16),

    #[error("epoch {0} parent hash mismatch")]
    ParentHashMismatch(u16),

    #[error("epoch {0} BLAKE3 hash verification failed")]
    EpochHashMismatch(u16),

    #[error("epoch {0} failed CoreIdentityVault read-only probe")]
    IdentityVaultProbeFailed(u16),

    #[error("snapshot integrity tampered: expected BLAKE3 {expected_hex}, got {actual_hex}")]
    SnapshotIntegrityTampered {
        expected_hex: String,
        actual_hex: String,
    },

    #[error("invalid snapshot format: {0}")]
    InvalidSnapshotFormat(String),
}

/// Alias matching the specification naming for cryptographic lineage & snapshot failures.
pub type LineageVerificationError = LineageError;
